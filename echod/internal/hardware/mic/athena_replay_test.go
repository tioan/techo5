//go:build !dot && !spot && !panel

package mic

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/HuskerMinion/techo5/echod/internal/lib/audio"
	"github.com/HuskerMinion/techo5/echod/internal/lib/subband"
)

// Recorded athena captures replayed through the path broadcast takes: decode, mix, cancel while the
// loopback plays, and, with models, level and detect. Every mix hears the same recording, which is
// the only fair way to compare them: two takes of the same words differ by more than the mixes do.
//
// A capture is what `techo5 tools echo --save` writes on the device with the daemon held: the frame
// athena.go hands the reader, six channels of S24_3LE at 16 kHz, the four microphones then the
// loopback. TECHO5_ATHENA_REC is a directory of them (*.raw) or one file. TECHO5_VENDOR is a
// directory with the vendor's AFE.cfg and coefficients (/vendor/etc/audio-algorithms, copied off a
// unit; they are never checked in), which adds the vendor beamformer to the mixes. TECHO5_MODELS adds
// wake word scores as replay_wake_test.go has them, TECHO5_WAKE picking the model; a session.log next
// to the captures gives each take its prompts in that test's format.
//
// TECHO5_ATHENA_OVER is a capture of the device playing with nobody talking (`techo5 tools echo
// --noise --save`). Each capture is then laid over it, its microphones added to the echo's and the
// echo's loopback kept, with TECHO5_ATHENA_OVER_DB the gain on the talker (default 0): the talker is
// found on the capture alone, and the frames between words measure the echo the canceller left. The
// Dot's measurements were made this way, takes laid over recorded music.
//
// A segments.txt next to the captures says where each utterance is, a line "<capture> <start s> <end
// s> [beam]" for each, with the beam that faces the talker where it is known. Its words then stand in
// for what athenaSplit finds, for the speech frames and the wake word, and the room is the gaps between
// them. Speech over the room is given full band and from 300 Hz to 4 kHz, where speech recognition
// listens: a beamformer that lifts its own microphones' hiss at the bottom of the band loses on the
// first and not on the second. Reports only.
func TestAthenaReplay(t *testing.T) {
	rec := os.Getenv("TECHO5_ATHENA_REC")
	if rec == "" {
		t.Skip("TECHO5_ATHENA_REC not set")
	}
	asShow8(t)

	files, dir := []string{rec}, filepath.Dir(rec)
	if st, err := os.Stat(rec); err != nil {
		t.Fatal(err)
	} else if st.IsDir() {
		files, _ = filepath.Glob(filepath.Join(rec, "*.raw"))
		dir = rec
	}
	sort.Strings(files)
	if len(files) == 0 {
		t.Fatalf("no *.raw in %s", rec)
	}

	mixes := athenaMixes(t)
	var echo []byte
	talkerGain := 1.0
	if over := os.Getenv("TECHO5_ATHENA_OVER"); over != "" {
		var err error
		if echo, err = os.ReadFile(over); err != nil {
			t.Fatal(err)
		}
		var db float64
		if _, err := fmt.Sscan(os.Getenv("TECHO5_ATHENA_OVER_DB"), &db); err == nil {
			talkerGain = math.Pow(10, db/20)
		}
		t.Logf("laid over %s, talker at %+.1f dB", filepath.Base(over), 20*math.Log10(talkerGain))
	}
	prompts := sessionPrompts(t, filepath.Join(dir, "session.log"))
	segments := athenaSegments(t, filepath.Join(dir, "segments.txt"))

	for _, file := range files {
		raw, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		name := strings.TrimSuffix(filepath.Base(file), filepath.Ext(file))
		frames := len(raw) / (FrameSamples * Channels * Bits / 8)
		t.Logf("%s: %.1f s", name, float64(frames)*FrameSamples/Rate)

		// The talker is found once, on the plain average, and every mix is judged on the same frames:
		// a threshold per mix would count fewer frames for whichever hears the talker worse, and
		// flatter it.
		base := athenaReplay(raw, Average{}, false)
		parts := athenaSplit(base.out, base.playing)
		if segs, ok := segments[name]; ok {
			parts = parts.withSegments(segs, len(base.out)/FrameSamples)
		}
		if echo != nil {
			if slices.Contains(base.playing, true) {
				t.Logf("  %s plays already: not laid over the echo", name)
				continue
			}
			raw = athenaOverlay(raw, echo, talkerGain)
			parts = parts.overEcho(len(raw) / (FrameSamples * Channels * Bits / 8))
		}
		t.Logf("  %d speech frames in %d stretches, %d quiet, %d with playback",
			len(parts.speech), len(parts.stretches), len(parts.quiet), len(parts.echo))

		for _, m := range mixes {
			run := athenaReplay(raw, m.make(), m.onMix)
			run.beamCount = m.beams
			t.Log("  " + athenaReport(m.name, run, parts))
			if sc := athenaMeasure(run, parts); len(sc.takes) > 0 {
				t.Log("  " + athenaTakesLine(m.name, sc.takes))
			}
		}

		models := os.Getenv("TECHO5_MODELS")
		if models == "" {
			continue
		}
		model := replayWakeModel(t, models)
		at := prompts[name]
		for _, m := range mixes {
			trace := scoreWake(t, raw, m.make(), model, m.onMix)
			cut := model.Config.ProbabilityCutoff
			var line string
			if len(at) > 0 {
				hit, falses := detections(trace, at, cut)
				line = fmt.Sprintf("@%.2f %d/%d prompts, %d false", cut, hit, len(at), falses)
			} else {
				hit, falses := stretchDetections(trace, parts.stretches, cut)
				line = fmt.Sprintf("@%.2f %d/%d stretches, %d elsewhere", cut, hit, len(parts.stretches), falses)
				if tks := parts.takes(); len(tks) > 0 {
					got := stretchHits(trace, parts.stretches, cut)
					line += "; per take"
					for _, tk := range tks {
						n := 0
						for _, k := range tk.stretches {
							if got[k] {
								n++
							}
						}
						line += fmt.Sprintf(" b%d %d/%d", tk.beam, n, len(tk.stretches))
					}
				}
			}
			t.Logf("  %-22s wake %s: %s", m.name, model.Phrase, line)
		}
	}
}

type athenaMix struct {
	name string
	make func() Mixer

	// onMix cancels as CancelOnMix would, whatever this build sets it to.
	onMix bool

	// beams is how many beams a steering mix has.
	beams int
}

// athenaMixes is what is compared: the center microphone, the average, the superdirective beam where
// the build has a measured geometry (arrayGeometry), and the vendor beamformer when TECHO5_VENDOR has
// its files. Delay and sum is left out: its delays are the Dot's ring, not athena's array.
func athenaMixes(t *testing.T) []athenaMix {
	out := []athenaMix{
		{"center", func() Mixer { return Center{} }, false, 0},
		{"average", func() Mixer { return Average{} }, CancelOnMix, 0},
	}
	// While playing, the canceller replaces the mix with its own input, so two mixes that differ only
	// in how they are canceled are two lines.
	if !CancelOnMix {
		out = append(out, athenaMix{"avg on mix", func() Mixer { return Average{} }, true, 0})
	}
	// The superdirective beam's null on the speaker only pays if the canceller then reads the beam
	// (heldPath), which it does where CancelOnMix, so it is canceled that way here.
	if len(arrayGeometry) == Mics {
		out = append(out, athenaMix{"superdir", func() Mixer { return newSteered() }, true, 0})
	}
	vendor := os.Getenv("TECHO5_VENDOR")
	if vendor == "" {
		return out
	}
	w, err := subband.Load(vendor)
	if err != nil {
		t.Fatalf("TECHO5_VENDOR: %v", err)
	}
	if w.Inputs() > Mics {
		t.Logf("vendor front end %q wants %d microphones, the capture has %d: left out", w.Name(), w.Inputs(), Mics)
		return out
	}
	t.Logf("vendor front end %q, %d beams", w.Name(), w.Beams())
	return append(out, athenaMix{"beamformer", func() Mixer { return w.New() }, CancelOnMix, w.Beams()})
}

// athenaRun is one mix over one capture, a 20 ms frame at a time as the reader hands them on.
type athenaRun struct {
	out []int16

	// playing is per frame whether the loopback carried anything, and canceled whether the canceller
	// replaced the mix for it.
	playing, canceled []bool

	// beams is per frame the beam a steering mix listened to, nil for one that does not steer, and
	// beamCount how many it has to choose from.
	beams     []int
	beamCount int

	bestERLE float64
}

// steering is a mix that can say which way it listens.
type steering interface{ Beam() int }

// athenaReplay runs a capture through Mix and the canceller as broadcast does, with canceling on as
// it ships, onMix standing in for CancelOnMix.
func athenaReplay(raw []byte, mixer Mixer, onMix bool) athenaRun {
	c := newCanceller()
	setReplayEngine(c)

	var run athenaRun
	period := FrameSamples * Channels * Bits / 8
	steer, steers := mixer.(steering)
	ref := make([]int16, FrameSamples)
	for off := 0; off+period <= len(raw); off += period {
		block := raw[off : off+period]
		mics := Decode(block)
		frame := mixFrame(mixer, block, mics)

		referenceInto(block, ref)
		run.playing = append(run.playing, playing(ref))

		canceled := c.apply(block, cancelInputFor(onMix, mixer, mics, frame))
		if canceled != nil {
			frame = canceled
		}
		run.canceled = append(run.canceled, canceled != nil)
		if steers {
			run.beams = append(run.beams, steer.Beam())
		}
		run.out = append(run.out, frame...)
	}
	run.bestERLE = float64(c.best.Load()) / 1000
	return run
}

// athenaParts sorts a capture's frames: speech is a frame well over the room with nothing playing,
// quiet one at the room's own level, echo one with the loopback carrying something, whatever else
// the room held. stretches are the speech frames run together into utterances.
type athenaParts struct {
	speech, quiet, echo []int
	stretches           [][2]int // first and last frame

	// facing is per stretch the beam that faces the talker, -1 where it is not known.
	facing []int
}

const (
	// speechOverFloor is how far over the room a frame has to be to count as the talker, in dB.
	speechOverFloor = 10

	// stretchBridge is the longest gap inside one utterance and stretchShortest the least of one, in
	// frames: 300 ms and 200 ms.
	stretchBridge, stretchShortest = 15, 10
)

func athenaSplit(out []int16, isPlaying []bool) athenaParts {
	ps := framePowers(out)
	var still []float64
	for i, p := range ps {
		if i < len(isPlaying) && !isPlaying[i] {
			still = append(still, p)
		}
	}
	var parts athenaParts
	if len(still) == 0 {
		for i := range ps {
			parts.echo = append(parts.echo, i)
		}
		return parts
	}
	slices.Sort(still)
	floor := still[len(still)/10]
	over := floor * math.Pow(10, speechOverFloor/10.0)

	for i, p := range ps {
		switch {
		case i < len(isPlaying) && isPlaying[i]:
			parts.echo = append(parts.echo, i)
		case p >= over:
			parts.speech = append(parts.speech, i)
		case p <= floor*2:
			parts.quiet = append(parts.quiet, i)
		}
	}

	for _, i := range parts.speech {
		if n := len(parts.stretches); n > 0 && i-parts.stretches[n-1][1] <= stretchBridge {
			parts.stretches[n-1][1] = i
			continue
		}
		parts.stretches = append(parts.stretches, [2]int{i, i})
	}
	parts.stretches = slices.DeleteFunc(parts.stretches, func(s [2]int) bool {
		return s[1]-s[0]+1 < stretchShortest
	})
	return parts
}

// overEchoSettle is how long the canceller is given before what it leaves counts, in frames: three
// seconds, as the Dot's replay gives it.
const overEchoSettle = 150

// overEcho is the parts once a capture of frames frames is laid over an echo: every frame plays. The
// words are where they were, and the room between them, once the canceller has settled, is the echo
// with whatever the canceller left of it.
func (p athenaParts) overEcho(frames int) athenaParts {
	p.echo = make([]int, frames)
	for i := range p.echo {
		p.echo[i] = i
	}
	p.quiet = slices.DeleteFunc(slices.Clone(p.quiet), func(i int) bool { return i < overEchoSettle })
	return p
}

// segmentGap is how far from a word a frame has to be to count as the room between words, in frames:
// 300 ms, past the word's own reverberation.
const segmentGap = 15

// withSegments replaces the speech frames and stretches with the utterances segs gives, in seconds,
// and the room with every frame of the frames captured that is segmentGap or further from a word:
// what a listener has to tell the words from is whatever fills the gaps between them, a radio or the
// room's own hum, not only the quietest moments, which in a quiet room are the microphones' own hiss.
func (p athenaParts) withSegments(segs []athenaSegment, frames int) athenaParts {
	frame := float64(FrameSamples) / Rate
	in, near := map[int]bool{}, map[int]bool{}
	p.speech, p.stretches, p.facing = nil, nil, nil
	for _, seg := range segs {
		first, last := int(seg.start/frame), int(seg.end/frame)
		p.stretches = append(p.stretches, [2]int{first, last})
		p.facing = append(p.facing, seg.beam)
		for i := first; i <= last; i++ {
			p.speech = append(p.speech, i)
			in[i] = true
		}
		for i := first - segmentGap; i <= last+segmentGap; i++ {
			near[i] = true
		}
	}
	p.quiet = nil
	for i := range frames {
		if !near[i] {
			p.quiet = append(p.quiet, i)
		}
	}
	return p
}

// athenaSegment is one utterance, in seconds, and the beam facing the talker or -1.
type athenaSegment struct {
	start, end float64
	beam       int
}

// athenaSegments reads segments.txt: per capture its utterances. A missing file is none.
func athenaSegments(t *testing.T, path string) map[string][]athenaSegment {
	t.Helper()
	out := map[string][]athenaSegment{}
	b, err := os.ReadFile(path)
	if err != nil {
		return out
	}
	for n, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Fields(line)
		seg := athenaSegment{beam: -1}
		var err error
		if len(f) == 3 || len(f) == 4 {
			_, err = fmt.Sscan(f[1]+" "+f[2], &seg.start, &seg.end)
			if err == nil && len(f) == 4 {
				_, err = fmt.Sscan(f[3], &seg.beam)
			}
		}
		if len(f) < 3 || len(f) > 4 || err != nil || seg.end <= seg.start {
			t.Fatalf("%s:%d: want \"<capture> <start s> <end s> [beam]\", got %q", path, n+1, line)
		}
		out[f[0]] = append(out[f[0]], seg)
	}
	return out
}

// speechBandOf is s through a second-order high-pass at 300 Hz and low-pass at 4 kHz, the band
// speech recognition listens in.
func speechBandOf(s []int16) []int16 {
	hp, lp := newBiquad(300, true), newBiquad(4000, false)
	out := make([]int16, len(s))
	for i, v := range s {
		y := lp.step(hp.step(float64(v)))
		out[i] = int16(max(-32768, min(32767, math.Round(y))))
	}
	return out
}

// biquad is a Butterworth second-order section at Rate (the Audio EQ Cookbook's, Q 1/sqrt 2).
type biquad struct{ b0, b1, b2, a1, a2, x1, x2, y1, y2 float64 }

func newBiquad(hz float64, high bool) *biquad {
	w := 2 * math.Pi * hz / Rate
	alpha := math.Sin(w) / math.Sqrt2
	c := math.Cos(w)
	a0 := 1 + alpha
	q := &biquad{a1: -2 * c / a0, a2: (1 - alpha) / a0}
	if high {
		q.b0, q.b1, q.b2 = (1+c)/2/a0, -(1+c)/a0, (1+c)/2/a0
	} else {
		q.b0, q.b1, q.b2 = (1-c)/2/a0, (1-c)/a0, (1-c)/2/a0
	}
	return q
}

func (q *biquad) step(x float64) float64 {
	y := q.b0*x + q.b1*q.x1 + q.b2*q.x2 - q.a1*q.y1 - q.a2*q.y2
	q.x2, q.x1, q.y2, q.y1 = q.x1, x, q.y1, y
	return y
}

func framePowers(s []int16) []float64 {
	var ps []float64
	for i := 0; i+FrameSamples <= len(s); i += FrameSamples {
		ps = append(ps, power(s[i:i+FrameSamples]))
	}
	return ps
}

// athenaScore is what one mix did with one capture: the talker over the room, the room itself, the
// echo left while playing, and for a steering mix how often it switched and where it mostly listened.
type athenaScore struct {
	speechOver, roomDBFS, echoDBFS float64

	// speechBand is speechOver from 300 Hz to 4 kHz, and takes the same per take: the run of
	// stretches facing one beam, as segments.txt gives them.
	speechBand float64
	takes      []athenaTake

	canceled int
	bestERLE float64
	lagMs    int

	steers           bool
	onTarget         float64 // of the speech frames with a known talker, the share listened to within a beam of them; NaN without
	switchesPerMin   float64
	mostBeam         int
	mostBeamFraction float64
}

// athenaMeasure scores a run on the frames athenaSplit chose.
//
// A mix through the filter bank comes out later than the others, so its frames are lined up with the
// average's first (athenaLag); judged unshifted it would be scored on the frames before each word.
func athenaMeasure(run athenaRun, parts athenaParts) athenaScore {
	ps := framePowers(run.out)
	lag := athenaLag(ps, parts)
	mean := func(idx []int) float64 {
		var sum float64
		var n int
		for _, i := range idx {
			if j := i + lag; j >= 0 && j < len(ps) {
				sum += ps[j]
				n++
			}
		}
		if n == 0 {
			return math.NaN()
		}
		return sum / float64(n)
	}
	dbfs := func(p float64) float64 { return 10 * math.Log10(p/(32768*32768)) }

	over := func(speech, quiet float64) float64 {
		return 10 * math.Log10(math.Max(speech-quiet, quiet*1e-3)/quiet)
	}
	speech, quiet := mean(parts.speech), mean(parts.quiet)
	full := ps
	ps = framePowers(speechBandOf(run.out))
	speechBand := over(mean(parts.speech), mean(parts.quiet))
	var takes []athenaTake
	for _, tk := range parts.takes() {
		var idx []int
		for _, k := range tk.stretches {
			for i := parts.stretches[k][0]; i <= parts.stretches[k][1]; i++ {
				idx = append(idx, i)
			}
		}
		tk.speechBand = over(mean(idx), mean(parts.quiet))
		takes = append(takes, tk)
	}
	ps = full
	sc := athenaScore{
		speechOver: over(speech, quiet),
		speechBand: speechBand,
		takes:      takes,
		roomDBFS:   dbfs(quiet),
		echoDBFS:   dbfs(mean(parts.echo)),
		bestERLE:   run.bestERLE,
		lagMs:      lag * FrameSamples * 1000 / Rate,
	}
	for _, c := range run.canceled {
		if c {
			sc.canceled++
		}
	}
	if run.beams != nil {
		sc.steers = true
		switches, used := 0, map[int]int{}
		for i, b := range run.beams {
			used[b]++
			if i > 0 && b != run.beams[i-1] {
				switches++
			}
		}
		for b, n := range used {
			if n > used[sc.mostBeam] {
				sc.mostBeam = b
			}
		}
		var on, known int
		for k, st := range parts.stretches {
			if k >= len(parts.facing) || parts.facing[k] < 0 || run.beamCount == 0 {
				continue
			}
			for i := st[0]; i <= st[1]; i++ {
				j := i + lag
				if j < 0 || j >= len(run.beams) {
					continue
				}
				known++
				n := run.beamCount
				d := ((run.beams[j]-parts.facing[k])%n + n) % n
				if d <= 1 || d == n-1 {
					on++
				}
			}
		}
		sc.onTarget = math.NaN()
		if known > 0 {
			sc.onTarget = float64(on) / float64(known)
		}
		minutes := float64(len(run.beams)) * FrameSamples / Rate / 60
		sc.switchesPerMin = float64(switches) / minutes
		sc.mostBeamFraction = float64(used[sc.mostBeam]) / float64(len(run.beams))
	}
	return sc
}

// athenaTake is the stretches of one take, all facing the same beam, and how far they stood over the
// room from 300 Hz to 4 kHz.
type athenaTake struct {
	beam       int
	stretches  []int
	speechBand float64
}

// takes groups the stretches into takes: a run of them facing the same known beam.
func (p athenaParts) takes() []athenaTake {
	var out []athenaTake
	for k := range p.stretches {
		if k >= len(p.facing) || p.facing[k] < 0 {
			continue
		}
		if n := len(out); n > 0 && out[n-1].beam == p.facing[k] && out[n-1].stretches[len(out[n-1].stretches)-1] == k-1 {
			out[n-1].stretches = append(out[n-1].stretches, k)
			continue
		}
		out = append(out, athenaTake{beam: p.facing[k], stretches: []int{k}})
	}
	return out
}

// athenaTakesLine is the per take speech over the room, by the beam facing the talker.
func athenaTakesLine(name string, takes []athenaTake) string {
	line := fmt.Sprintf("%-11s per take, 300-4000 Hz:", name)
	for _, tk := range takes {
		line += fmt.Sprintf(" b%d %5.1f", tk.beam, tk.speechBand)
	}
	return line
}

// athenaReport is athenaMeasure as one line of the log.
func athenaReport(name string, run athenaRun, parts athenaParts) string {
	sc := athenaMeasure(run, parts)
	line := fmt.Sprintf("%-11s speech over room %5.1f dB (300-4000 Hz %5.1f), room %6.1f dBFS",
		name, sc.speechOver, sc.speechBand, sc.roomDBFS)
	if len(parts.echo) > 0 {
		line += fmt.Sprintf(", playing %6.1f dBFS, canceled %d frames, best ERLE %.1f dB",
			sc.echoDBFS, sc.canceled, sc.bestERLE)
	}
	if sc.lagMs != 0 {
		line += fmt.Sprintf(", %d ms later", sc.lagMs)
	}
	if sc.steers {
		line += fmt.Sprintf(", %.0f beam switches/min, beam %d %.0f%% of the time",
			sc.switchesPerMin, sc.mostBeam, 100*sc.mostBeamFraction)
		if !math.IsNaN(sc.onTarget) {
			line += fmt.Sprintf(", on the talker %.0f%% of the words", 100*sc.onTarget)
		}
	}
	return line
}

// athenaLag is how many frames later than the average a mix carries the talker: the shift, up to a
// tenth of a second, that puts the most of its power on the speech frames.
func athenaLag(ps []float64, parts athenaParts) int {
	if len(parts.speech) == 0 {
		return 0
	}
	best, lag := -1.0, 0
	for shift := range 6 {
		var sum float64
		for _, i := range parts.speech {
			if j := i + shift; j < len(ps) {
				sum += ps[j]
			}
		}
		if sum > best {
			best, lag = sum, shift
		}
	}
	return lag
}

// stretchHold is how long after an utterance ends the model may still be rising on it, in frames: its
// sliding window.
const stretchHold = 75

// stretchHits is per stretch whether the score crossed cut during it (or just after).
func stretchHits(trace []float64, stretches [][2]int, cut float64) []bool {
	got, _ := stretchCrossings(trace, stretches, cut)
	return got
}

// stretchDetections counts the stretches the score crossed cut during (or just after), and crossings
// anywhere else, for captures without prompts.
func stretchDetections(trace []float64, stretches [][2]int, cut float64) (hit, elsewhere int) {
	got, elsewhere := stretchCrossings(trace, stretches, cut)
	for _, g := range got {
		if g {
			hit++
		}
	}
	return hit, elsewhere
}

func stretchCrossings(trace []float64, stretches [][2]int, cut float64) (got []bool, elsewhere int) {
	// The latest stretch that has begun claims a crossing: two words close together overlap in their
	// holds, and a crossing during the second is the second's.
	in := func(i int) int {
		found := -1
		for k, s := range stretches {
			if i >= s[0] && i <= s[1]+stretchHold {
				found = k
			}
		}
		return found
	}
	got = make([]bool, len(stretches))
	above := false
	for i, s := range trace {
		if s >= cut && !above {
			if k := in(i); k >= 0 {
				got[k] = true
			} else {
				elsewhere++
			}
		}
		above = s >= cut
	}
	return got, elsewhere
}

// athenaOverlay lays talker over echo: the microphones summed, talker scaled by gain, and the echo's
// loopback in place of the talker's. A shorter echo is repeated.
func athenaOverlay(talker, echo []byte, gain float64) []byte {
	frameBytes := Channels * Bits / 8
	n := len(echo) / frameBytes * frameBytes
	out := make([]byte, len(talker)/frameBytes*frameBytes)
	get := func(b []byte, o int) float64 { return float64(audio.DecodeS24LE3(b[o : o+3])) }
	put := func(o int, v float64) {
		s := int32(max(-(1 << 23), min(1<<23-1, math.Round(v))))
		out[o], out[o+1], out[o+2] = byte(s), byte(s>>8), byte(s>>16)
	}
	for f := 0; f < len(out); f += frameBytes {
		e := f % n
		for ch := range Channels {
			o := ch * 3
			if ch < Mics {
				put(f+o, gain*get(talker, f+o)+get(echo, e+o))
			} else {
				put(f+o, get(echo, e+o))
			}
		}
	}
	return out
}

// athenaCapture builds a capture in the frame `techo5 tools echo --save` writes: mics[m] and ref
// (left; right stays silent), one sample per frame, as S24_3LE.
func athenaCapture(mics [][]float64, ref []float64) []byte {
	n := len(ref)
	frameBytes := Channels * Bits / 8
	raw := make([]byte, n*frameBytes)
	put := func(i, ch int, v float64) {
		s := int32(max(-1, min(1, v)) * (1<<23 - 1))
		o := i*frameBytes + ch*3
		raw[o], raw[o+1], raw[o+2] = byte(s), byte(s>>8), byte(s>>16)
	}
	for i := range n {
		for m := range Mics {
			put(i, m, mics[m][i])
		}
		put(i, RefFirst, ref[i])
	}
	return raw
}

// The harness itself, on a capture made here: two words on one microphone in a quiet room are found
// as two stretches, and the average hears them over the room, a quarter as loud as that microphone.
func TestAthenaReplayFindsTheTalker(t *testing.T) {
	asShow8(t)
	r := rand.New(rand.NewPCG(1, 2))
	n := 4 * Rate
	mics := make([][]float64, Mics)
	for m := range mics {
		mics[m] = make([]float64, n)
		for i := range mics[m] {
			mics[m][i] = 0.0005 * r.NormFloat64()
		}
	}
	for _, word := range [][2]float64{{1, 1.5}, {2.5, 3.2}} {
		for i := int(word[0] * Rate); i < int(word[1]*Rate); i++ {
			mics[2][i] += 0.2 * math.Sin(2*math.Pi*440*float64(i)/Rate)
		}
	}
	raw := athenaCapture(mics, make([]float64, n))

	center, average := athenaReplay(raw, Center{}, false), athenaReplay(raw, Average{}, false)
	if len(average.out) != n {
		t.Fatalf("average gave %d samples, want %d", len(average.out), n)
	}
	if slices.Contains(average.playing, true) || slices.Contains(average.canceled, true) {
		t.Error("the canceller ran with a silent loopback")
	}

	parts := athenaSplit(average.out, average.playing)
	if len(parts.stretches) != 2 {
		t.Fatalf("found %d stretches %v, want the two words", len(parts.stretches), parts.stretches)
	}
	for k, want := range [][2]int{{50, 74}, {125, 159}} {
		got := parts.stretches[k]
		if got[0] < want[0]-1 || got[0] > want[0]+1 || got[1] < want[1]-1 || got[1] > want[1]+1 {
			t.Errorf("stretch %d is frames %v, want about %v", k, got, want)
		}
	}

	// ch0 is the center mix and hears only the room; the words are on ch2.
	c, a := athenaMeasure(center, parts), athenaMeasure(average, parts)
	if a.speechOver < 30 || a.speechOver < c.speechOver+20 {
		t.Errorf("speech over the room: average %.1f dB, center %.1f; want the average to hear the words well over it",
			a.speechOver, c.speechOver)
	}
}

// With the loopback playing and the microphones hearing it, the canceller replaces the mix and takes
// the echo down, which the run reports.
func TestAthenaReplayCancelsWhilePlaying(t *testing.T) {
	asShow8(t)
	r := rand.New(rand.NewPCG(3, 4))
	n := 6 * Rate
	ref := make([]float64, n)
	for i := range ref {
		ref[i] = 0.1 * r.NormFloat64()
	}
	mics := make([][]float64, Mics)
	for m := range mics {
		mics[m] = make([]float64, n)
		for i := range mics[m] {
			// The speaker 12 samples away, a little later on each microphone, over a quiet room.
			if j := i - 12 - m; j >= 0 {
				mics[m][i] = 0.5*ref[j] + 0.0005*r.NormFloat64()
			}
		}
	}
	run := athenaReplay(athenaCapture(mics, ref), Average{}, false)

	canceled := 0
	for _, c := range run.canceled {
		if c {
			canceled++
		}
	}
	if canceled < len(run.canceled)*9/10 {
		t.Errorf("the canceller replaced %d of %d frames, want nearly all", canceled, len(run.canceled))
	}
	if run.bestERLE < 20 {
		t.Errorf("best ERLE %.1f dB, want the echo well down", run.bestERLE)
	}
}

// Laid over an echo, the words stay where they were and the frames between them carry the echo: the
// loopback is the echo's, so the canceller runs, and canceling the average leaves less of the echo
// than canceling one microphone when each microphone hears the speaker its own way.
func TestAthenaReplayLaysTheTalkerOverTheEcho(t *testing.T) {
	asShow8(t)
	r := rand.New(rand.NewPCG(5, 6))
	n := 8 * Rate

	talker := make([][]float64, Mics)
	for m := range talker {
		talker[m] = make([]float64, n)
		for i := range talker[m] {
			talker[m][i] = 0.0005 * r.NormFloat64()
		}
	}
	for i := 5 * Rate; i < 6*Rate; i++ {
		for m := range talker {
			talker[m][i] += 0.1 * math.Sin(2*math.Pi*440*float64(i)/Rate)
		}
	}

	ref := make([]float64, n)
	for i := range ref {
		ref[i] = 0.1 * r.NormFloat64()
	}
	// Each microphone hears the speaker plus noise of its own that the loopback does not explain:
	// averaging four halves that noise's power twice over, which a canceller on one microphone cannot.
	echoMics := make([][]float64, Mics)
	for m := range echoMics {
		echoMics[m] = make([]float64, n)
		for i := range echoMics[m] {
			if j := i - 12; j >= 0 {
				echoMics[m][i] = 0.3*ref[j] + 0.01*r.NormFloat64()
			}
		}
	}

	quietTalker := athenaCapture(talker, make([]float64, n))
	base := athenaReplay(quietTalker, Average{}, false)
	parts := athenaSplit(base.out, base.playing)
	if len(parts.stretches) != 1 {
		t.Fatalf("found %d stretches %v, want the one word", len(parts.stretches), parts.stretches)
	}

	over := athenaOverlay(quietTalker, athenaCapture(echoMics, ref), 1)
	parts = parts.overEcho(n / FrameSamples)
	onCenter := athenaMeasure(athenaReplay(over, Average{}, false), parts)
	onMix := athenaMeasure(athenaReplay(over, Average{}, true), parts)
	if onCenter.canceled == 0 || onMix.canceled == 0 {
		t.Fatalf("canceled %d and %d frames: the echo's loopback did not reach the canceller", onCenter.canceled, onMix.canceled)
	}
	if onMix.roomDBFS > onCenter.roomDBFS-4 {
		t.Errorf("left between the words: %.1f dBFS canceling the average, %.1f canceling ch0; want the average about 6 dB lower",
			onMix.roomDBFS, onCenter.roomDBFS)
	}
}

// The speech band keeps a tone inside it and takes most of one below it away.
func TestSpeechBandOfKeepsSpeechAndDropsHum(t *testing.T) {
	tone := func(hz float64) []int16 {
		out := make([]int16, Rate)
		for i := range out {
			out[i] = int16(10000 * math.Sin(2*math.Pi*hz*float64(i)/Rate))
		}
		return out
	}
	gain := func(hz float64) float64 {
		in := tone(hz)
		out := speechBandOf(in)
		return 10 * math.Log10(power(out[Rate/2:])/power(in[Rate/2:]))
	}
	if g := gain(1000); g < -1 || g > 1 {
		t.Errorf("1 kHz through the speech band: %.1f dB, want about 0", g)
	}
	if g := gain(60); g > -20 {
		t.Errorf("60 Hz through the speech band: %.1f dB, want well under -20", g)
	}
}
