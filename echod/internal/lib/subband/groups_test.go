package subband

import "testing"

func athenaGeometry(t *testing.T) geometry {
	t.Helper()
	for _, g := range known {
		if g.hardware == "Athena" {
			return g
		}
	}
	t.Fatal("no athena geometry")
	return geometry{}
}

// roomWith is one frame's in-band power on every beam: a quiet room, a source that never stops
// (a radio) heard loudest on radioBeam and less on its neighbors, and, while talking, a talker heard on
// talkerBeam and its neighbors over it.
func roomWith(beams, radioBeam, talkerBeam int, talking bool) []float32 {
	e := make([]float32, beams)
	for j := range e {
		e[j] = 1
	}
	near := func(center, j int) bool {
		d := (j - center + beams) % beams
		return d == 0 || d == 1 || d == beams-1
	}
	for j := range e {
		if j == radioBeam {
			e[j] += 400
		} else if near(radioBeam, j) {
			e[j] += 150
		}
		if talking {
			if j == talkerBeam {
				e[j] += 200
			} else if near(talkerBeam, j) {
				e[j] += 80
			}
		}
	}
	return e
}

// With a radio playing on one side and somebody talking on the other, the groups settle on the
// talker, though the radio is the loudest thing in the room the whole time, and stay there between
// words. The loudest beam would have been the radio's.
func TestGroupsFollowTheTalkerNotTheRadio(t *testing.T) {
	for _, size := range []int{1, 3} {
		g := athenaGeometry(t)
		g.group = size
		followsTheTalker(t, g)
	}
}

func followsTheTalker(t *testing.T, g geometry) {
	t.Helper()
	s := newGroups(g)
	const radio, talker = 2, 6

	frames := 0
	for range 6 { // six words of half a second, with half a second between them
		for i := range 125 {
			e := roomWith(g.Beams, radio, talker, i < 62)
			loudest := 0
			for j, v := range e {
				if v > e[loudest] {
					loudest = j
				}
			}
			if loudest != radio {
				t.Fatalf("frame %d: the loudest beam is %d, want the radio's (%d) for this test to mean anything", frames, loudest, radio)
			}
			s.choose(e)
			frames++
		}
	}
	if got := s.center(); got != talker {
		t.Errorf("groups of %d: listening around beam %d after %d frames, want the talker's %d", g.group, got, frames, talker)
	}

	// Between words nothing moves it.
	for range 250 {
		s.choose(roomWith(g.Beams, radio, talker, false))
	}
	if got := s.center(); got != talker {
		t.Errorf("groups of %d: two quiet seconds later listening around beam %d, want still %d", g.group, got, talker)
	}
}

// Held, the groups stay where they are whatever stands out, and choose again once let go.
func TestGroupsHoldStill(t *testing.T) {
	g := athenaGeometry(t)
	s := newGroups(g)
	for range 50 {
		s.choose(roomWith(g.Beams, -1, 6, false))
	}
	start := s.using

	s.holding = true
	for i := range 500 {
		s.choose(roomWith(g.Beams, -1, 3, i%100 < 50))
	}
	if s.using != start {
		t.Fatalf("held, the group moved from %d to %d", start, s.using)
	}

	s.holding = false
	for i := range 500 {
		s.choose(roomWith(g.Beams, -1, 3, i%100 < 50))
	}
	if got := s.center(); got != 3 {
		t.Errorf("let go, listening around beam %d, want the talker's 3", got)
	}
}

// A group is its beams summed, round the end of the circle too.
func TestGroupsMergeNeighborsRoundTheCircle(t *testing.T) {
	g := athenaGeometry(t)
	g.group = 3
	s := newGroups(g)
	s.using = g.Beams - 1 // beams 7, 0 and 1

	beams := make([]complex64, g.Beams*g.Bands)
	for j := range g.Beams {
		for band := range g.Bands {
			beams[j*g.Bands+band] = complex(float32(j+1), float32(band))
		}
	}
	out := make([]complex64, g.Bands)
	s.merge(beams, out)
	for band, v := range out {
		want := complex(float32(8+1+2), float32(3*band))
		if v != want {
			t.Fatalf("band %d: %v, want %v", band, v, want)
		}
	}
	if got := s.center(); got != 0 {
		t.Errorf("center of the group from beam 7 is %d, want 0", got)
	}
}
