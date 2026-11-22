//go:build (dot && !donut) || (!dot && !spot && !panel)

package mic

// What the replay tests share: a recorded capture run through the path broadcast takes, scored for
// the wake word. The Dot's (replay_test.go, replay_wake_test.go) and athena's (athena_replay_test.go)
// read different recordings through the same pieces.

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/zserge/microwakeword"

	"github.com/HuskerMinion/techo5/echod/internal/lib/mwwfront"
	"github.com/HuskerMinion/techo5/echod/internal/lib/wake"
)

// setReplayEngine honours TECHO5_AEC: "webrtc" runs the helper process (techo5-aec on PATH), anything
// else the built-in filter. A helper that will not start is a failure here, not a silent fallback: the
// point of the run is to compare engines.
func setReplayEngine(c *canceller) {
	want := os.Getenv("TECHO5_AEC")
	if want == "" || want == "builtin" {
		return
	}
	args := strings.Fields(os.Getenv("TECHO5_AEC_ARGS"))
	if len(args) == 0 {
		args = []string{"--ns", "low"}
	}
	e, err := startExternal(args...)
	if err != nil {
		panic("echo canceller helper " + want + ": " + err.Error())
	}
	c.ext, c.engine = e, "webrtc"
}

// replayWakeModel is TECHO5_WAKE (default okay_nabu) out of the microWakeWord models in dir, with the
// model's own published cutoff: on the device the threshold is Home Assistant's.
func replayWakeModel(t *testing.T, dir string) wake.Model {
	t.Helper()
	id := os.Getenv("TECHO5_WAKE")
	if id == "" {
		id = "okay_nabu"
	}
	installed, err := wake.Installed(dir)
	if err != nil {
		t.Fatal(err)
	}
	m, ok := wake.Find(installed, id)
	if !ok {
		t.Fatalf("no model %q in %s", id, dir)
	}
	var manifest struct {
		Micro struct {
			Cutoff float64 `json:"probability_cutoff"`
		} `json:"micro"`
	}
	if data, err := os.ReadFile(filepath.Join(dir, id+".json")); err == nil && json.Unmarshal(data, &manifest) == nil {
		m.Config.ProbabilityCutoff = manifest.Micro.Cutoff
	}
	if m.Config.ProbabilityCutoff <= 0 {
		t.Fatalf("no probability_cutoff in %s.json", id)
	}
	return m
}

// promptWindow is how long after a prompt its utterance can end: reaction, "Okay Nabu", and the model's
// sliding window.
const promptWindow = 4.0

// sessionPrompts reads micsession.sh's log: for every take, its prompts in seconds from the take's start.
func sessionPrompts(t *testing.T, path string) map[string][]float64 {
	t.Helper()
	out := map[string][]float64{}
	f, err := os.Open(path)
	if err != nil {
		return out
	}
	defer f.Close()

	start := map[string]float64{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 3 {
			continue
		}
		when, err := strconv.ParseFloat(fields[0], 64)
		if err != nil {
			continue
		}
		switch fields[1] {
		case "start":
			start[fields[2]] = when
		case "prompt":
			if s, ok := start[fields[2]]; ok {
				out[fields[2]] = append(out[fields[2]], when-s)
			}
		}
	}
	return out
}

// detections counts prompts whose window the score crossed cut in, and crossings outside every window.
func detections(trace []float64, prompts []float64, cut float64) (hit, falses int) {
	frame := float64(FrameSamples) / Rate
	inWindow := func(i int) int {
		t := float64(i) * frame
		for k, p := range prompts {
			if t >= p && t <= p+promptWindow {
				return k
			}
		}
		return -1
	}
	got := make([]bool, len(prompts))
	above := false
	for i, s := range trace {
		if s >= cut && !above {
			if k := inWindow(i); k >= 0 {
				got[k] = true
			} else {
				falses++
			}
		}
		above = s >= cut
	}
	for _, g := range got {
		if g {
			hit++
		}
	}
	return hit, falses
}

func windowBest(trace []float64, prompt float64) float64 {
	frame := float64(FrameSamples) / Rate
	best := 0.0
	for i := int(prompt / frame); i < len(trace) && float64(i)*frame <= prompt+promptWindow; i++ {
		best = max(best, trace[i])
	}
	return best
}

// replayGain is TECHO5_GAIN: a fixed gain ahead of the leveler, standing in for more analog gain than
// the capture was taken with.
var replayGain = func() float64 {
	var g float64
	if _, err := fmt.Sscan(os.Getenv("TECHO5_GAIN"), &g); err != nil || g <= 0 {
		return 1
	}
	return g
}()

var replayPostGain = func() float64 {
	var g float64
	if _, err := fmt.Sscan(os.Getenv("TECHO5_POSTGAIN"), &g); err != nil || g <= 0 {
		return 1
	}
	return g
}()

// scoreWake is the sliding-window score after every 20 ms frame, canceling as cancelInputFor does
// with onMix in place of CancelOnMix.
func scoreWake(t *testing.T, raw []byte, mixer Mixer, m wake.Model, onMix bool) []float64 {
	t.Helper()
	det, err := microwakeword.NewDetector(m.Config)
	if err != nil {
		t.Fatal(err)
	}
	c, l := newCanceller(), newLeveler()
	setReplayEngine(c)
	// The env is read here because detect imports this package; the step goes by mwwfront.StepMs, as
	// the daemon's does, so a manifest without one is 20 ms here too.
	var exact *mwwfront.Frontend
	if os.Getenv("TECHO5_WAKE_FRONTEND") == "exact" {
		exact = mwwfront.New(m.Config.FeaturesStepMs)
	}
	var pending []int16

	frameBytes := Channels * Bits / 8
	period := FrameSamples * frameBytes
	var trace []float64
	for off := 0; off+period <= len(raw); off += period {
		block := raw[off : off+period]
		mics := Decode(block)
		frame := mixFrame(mixer, block, mics)
		if canceled := c.apply(block, cancelInputFor(onMix, mixer, mics, frame)); canceled != nil {
			frame = canceled
		}
		frame = append([]int16(nil), frame...)
		if replayGain != 1 {
			for i, v := range frame {
				frame[i] = int16(max(-32768, min(32767, float64(v)*replayGain)))
			}
		}
		// TECHO5_LEVEL=off skips the leveler; TECHO5_POSTGAIN is gain in front of the detector, after
		// whatever leveling ran. Both exist because the leveler adapts to the room after the canceller,
		// and over music the residual is what it adapts to.
		if os.Getenv("TECHO5_LEVEL") != "off" {
			l.apply(frame)
		}
		if replayPostGain != 1 {
			for i, v := range frame {
				frame[i] = int16(max(-32768, min(32767, float64(v)*replayPostGain)))
			}
		}
		// The daemon reads the sliding average against the cutoff, not ProcessAudio's result.
		if exact == nil {
			det.ProcessAudio(frame)
		} else {
			pending = append(pending, frame...)
			for len(pending) >= exact.WindowSamples() {
				q := make([]int8, mwwfront.Channels)
				mwwfront.Quantize(exact.ProcessFrame(pending[:exact.WindowSamples()]), q)
				det.ProcessFeatures([][]int8{q})
				pending = pending[exact.StepSamples():]
			}
		}
		trace = append(trace, det.SlidingAverage())
	}
	return trace
}

func power(s []int16) float64 {
	var sum float64
	for _, v := range s {
		sum += float64(v) * float64(v)
	}
	return sum / float64(len(s))
}
