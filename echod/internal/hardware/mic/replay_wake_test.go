//go:build dot && !donut

package mic

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/HuskerMinion/techo5/echod/internal/config"
)

// Wake word scores on recorded Dot captures, through the path the daemon runs: mix, cancel while the
// loopback plays, level, detect. Both front ends hear the same audio, which is the only fair comparison:
// detection varies too much between utterances for one-at-a-time tests to mean anything.
//
// TECHO5_MICBENCH is a capture directory (tools/micbench in techo5-dot) and TECHO5_MODELS a directory of
// microWakeWord models; TECHO5_WAKE picks one (default okay_nabu). When the directory's session.log has
// prompts for a take, each prompt is scored on its own: the window from the prompt to promptWindow after
// it holds one utterance, and a crossing anywhere else is a false accept. TECHO5_WAKE_FRONTEND=exact
// scores with the exact feature front end (mwwfront) in place of the detector's own. Reports only.
func TestReplayWakeScores(t *testing.T) {
	dir, models := os.Getenv("TECHO5_MICBENCH"), os.Getenv("TECHO5_MODELS")
	if dir == "" || models == "" {
		t.Skip("TECHO5_MICBENCH or TECHO5_MODELS not set")
	}
	m := replayWakeModel(t, models)
	// config.DefaultThreshold is what the daemon ships with; 0.83 is what the Echo Show 5 runs with in
	// Home Assistant. The model's published cutoff is the strictest of the three.
	cutoffs := []float64{m.Config.ProbabilityCutoff, config.DefaultThreshold, 0.83}
	t.Logf("%s, published cutoff %.2f; also scored at the daemon default %.2f and the Show's %.2f",
		m.Phrase, cutoffs[0], cutoffs[1], cutoffs[2])

	prompts := sessionPrompts(t, filepath.Join(dir, "session.log"))

	takes, _ := filepath.Glob(filepath.Join(dir, "*.s24"))
	sort.Strings(takes)
	for _, take := range takes {
		name := strings.TrimSuffix(filepath.Base(take), ".s24")
		raw, err := os.ReadFile(take)
		if err != nil {
			t.Fatal(err)
		}
		at := prompts[name]
		t.Logf("%s (%d prompts)", name, len(at))
		for _, fe := range []struct {
			name  string
			mixer Mixer
		}{{"center (old)", Center{}}, {"average of 7", Average{}}} {
			trace := scoreWake(t, raw, fe.mixer, m, CancelOnMix)
			line := fmt.Sprintf("  %-13s", fe.name)
			for _, cut := range cutoffs {
				hit, falses := detections(trace, at, cut)
				if len(at) > 0 {
					line += fmt.Sprintf("  @%.2f %d/%d hit, %d false", cut, hit, len(at), falses)
				} else {
					line += fmt.Sprintf("  @%.2f %d crossings", cut, falses)
				}
			}
			if len(at) > 0 {
				line += "  per prompt best:"
				for _, p := range at {
					line += fmt.Sprintf(" %.2f", windowBest(trace, p))
				}
			}
			t.Log(line)
			if dir := os.Getenv("TECHO5_TRACE"); dir != "" {
				out, err := os.Create(filepath.Join(dir, name+"-"+strings.Fields(fe.name)[0]+".csv"))
				if err != nil {
					t.Fatal(err)
				}
				for i, v := range trace {
					fmt.Fprintf(out, "%.3f,%.4f\n", float64(i)*float64(FrameSamples)/Rate, v)
				}
				out.Close()
			}
		}
	}
}
