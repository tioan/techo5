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
// to the captures gives each take its prompts in that test's format. Reports only.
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
	prompts := sessionPrompts(t, filepath.Join(dir, "session.log"))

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
		base := athenaReplay(raw, Average{})
		parts := athenaSplit(base.out, base.playing)
		t.Logf("  %d speech frames in %d stretches, %d quiet, %d with playback",
			len(parts.speech), len(parts.stretches), len(parts.quiet), len(parts.echo))

		for _, m := range mixes {
			run := athenaReplay(raw, m.make())
			t.Log("  " + athenaReport(m.name, run, parts))
		}

		models := os.Getenv("TECHO5_MODELS")
		if models == "" {
			continue
		}
		model := replayWakeModel(t, models)
		at := prompts[name]
		for _, m := range mixes {
			trace := scoreWake(t, raw, m.make(), model)
			cut := model.Config.ProbabilityCutoff
			var line string
			if len(at) > 0 {
				hit, falses := detections(trace, at, cut)
				line = fmt.Sprintf("@%.2f %d/%d prompts, %d false", cut, hit, len(at), falses)
			} else {
				hit, falses := stretchDetections(trace, parts.stretches, cut)
				line = fmt.Sprintf("@%.2f %d/%d stretches, %d elsewhere", cut, hit, len(parts.stretches), falses)
			}
			t.Logf("  %-22s wake %s: %s", m.name, model.Phrase, line)
		}
	}
}

type athenaMix struct {
	name string
	make func() Mixer
}

// athenaMixes is what is compared: the center microphone, the average, and the vendor beamformer when
// TECHO5_VENDOR has its files. Delay and sum is left out: its delays are the Dot's ring, not athena's
// array.
func athenaMixes(t *testing.T) []athenaMix {
	out := []athenaMix{
		{"center", func() Mixer { return Center{} }},
		{"average", func() Mixer { return Average{} }},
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
	return append(out, athenaMix{"beamformer", func() Mixer { return w.New() }})
}

// athenaRun is one mix over one capture, a 20 ms frame at a time as the reader hands them on.
type athenaRun struct {
	out []int16

	// playing is per frame whether the loopback carried anything, and canceled whether the canceller
	// replaced the mix for it.
	playing, canceled []bool

	// beams is per frame the beam a steering mix listened to, nil for one that does not steer.
	beams []int

	bestERLE float64
}

// steering is a mix that can say which way it listens.
type steering interface{ Beam() int }

// athenaReplay runs a capture through Mix and the canceller as broadcast does, with canceling on as
// it ships.
func athenaReplay(raw []byte, mixer Mixer) athenaRun {
	c := newCanceller()
	setReplayEngine(c)

	var run athenaRun
	period := FrameSamples * Channels * Bits / 8
	steer, steers := mixer.(steering)
	ref := make([]int16, FrameSamples)
	for off := 0; off+period <= len(raw); off += period {
		block := raw[off : off+period]
		mics := Decode(block)
		frame := mixer.Mix(mics)

		referenceInto(block, ref)
		run.playing = append(run.playing, playing(ref))

		canceled := c.apply(block, cancelInput(mixer, mics, frame))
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
	canceled                       int
	bestERLE                       float64
	lagMs                          int

	steers           bool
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

	speech, quiet := mean(parts.speech), mean(parts.quiet)
	sc := athenaScore{
		speechOver: 10 * math.Log10(math.Max(speech-quiet, quiet*1e-3)/quiet),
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
		minutes := float64(len(run.beams)) * FrameSamples / Rate / 60
		sc.switchesPerMin = float64(switches) / minutes
		sc.mostBeamFraction = float64(used[sc.mostBeam]) / float64(len(run.beams))
	}
	return sc
}

// athenaReport is athenaMeasure as one line of the log.
func athenaReport(name string, run athenaRun, parts athenaParts) string {
	sc := athenaMeasure(run, parts)
	line := fmt.Sprintf("%-11s speech over room %5.1f dB, room %6.1f dBFS", name, sc.speechOver, sc.roomDBFS)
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

// stretchDetections counts the stretches the score crossed cut during (or just after), and crossings
// anywhere else, for captures without prompts.
func stretchDetections(trace []float64, stretches [][2]int, cut float64) (hit, elsewhere int) {
	in := func(i int) int {
		for k, s := range stretches {
			if i >= s[0] && i <= s[1]+stretchHold {
				return k
			}
		}
		return -1
	}
	got := make([]bool, len(stretches))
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
	for _, g := range got {
		if g {
			hit++
		}
	}
	return hit, elsewhere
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

	center, average := athenaReplay(raw, Center{}), athenaReplay(raw, Average{})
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
	run := athenaReplay(athenaCapture(mics, ref), Average{})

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
