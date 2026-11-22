package subband

// Listening to the beam, or a group of neighboring beams, whose speech stands out furthest over its
// own room.
//
// The loudest beam is the wrong thing to follow: between words the loudest thing in a room is
// whatever keeps sounding, a radio or a television, and a beam that turns to it hears the next word
// from the side. Measured on athena (2026-11-22), the loudest beam heard speech 2 dB under all four
// microphones averaged with a radio in the room, while the beam that faced the talker heard it 4.7 dB
// over. So each beam's level is set against a floor that follows the quietest it has been lately:
// something that keeps sounding raises its own beam's floor and stands out over it no more than the
// room does, and a talker stands out from wherever they are while they talk.
//
// A geometry can sum neighbors rather than take one beam, as athena's own front end does with three
// ("ASR GroupBeamMergerV2 3beamsGroup" in its AFE.cfg), so a talker between two beams is heard whole.
// A group takes over only once it has stood out further than the one being listened to, by
// groupMargin, for groupHoldFrames frames in a row.

// groupLowHz and groupHighHz are the band the groups are judged on, as athena's front end judges its
// beams ("Start/Stop Freq for Err"): below it a small array has no direction to speak of, above it
// little of speech is left.
const (
	groupLowHz  = 500
	groupHighHz = 4500
)

const (
	// groupMargin is how much further a group has to stand out over its room than the one being
	// listened to before it is worth switching to, about 1 dB, as athena's front end switches. Asking
	// for 1.6 halved how often one beam switched with a radio playing, but heard the words 0.3 to 0.6
	// dB less clearly over it (recordings from a unit, 2026-11-22).
	groupMargin = 1.26

	// groupHoldFrames is how many frames in a row it has to, 96 ms at athena's 8 ms frames, as athena's
	// front end holds.
	groupHoldFrames = 12

	// groupFast is how quickly a beam's level follows what it hears, per frame: about 20 frames, a
	// syllable.
	groupFast = 0.95

	// groupFloorRise is how fast a beam's floor creeps up toward a level that has gone up and stayed,
	// per frame: half a dB a second at 8 ms frames. Down it follows at once, so a quiet moment sets it.
	groupFloorRise = 1.001
)

// band is the subband a frequency falls in. The bank spans 8 kHz whatever its width.
func (g geometry) band(hz int) int { return hz * g.Bands / 8000 }

// groups chooses among the geometry's groups of g.group neighbors: group k is beams k, k+1, ...
// round the circle, and with g.group 1 simply beam k.
type groups struct {
	g geometry

	// level and floor are each beam's smoothed in-band power and the floor under it; started says
	// they have been seeded from a first frame.
	level, floor []float32
	started      bool

	// using is the group listened to, winning the one that has stood out further for held frames.
	using, winning, held int

	// holding keeps using where it is (Beamformer.Hold).
	holding bool

	stand []float32
}

func newGroups(g geometry) *groups {
	return &groups{
		g:     g,
		level: make([]float32, g.Beams),
		floor: make([]float32, g.Beams),
		stand: make([]float32, g.Beams),
	}
}

// choose takes one frame's in-band power for every beam and moves to another group if it has stood
// out further for long enough.
func (s *groups) choose(energy []float32) {
	for j, e := range energy {
		if !s.started {
			s.level[j], s.floor[j] = e, e
			continue
		}
		s.level[j] = groupFast*s.level[j] + (1-groupFast)*e
		if s.level[j] < s.floor[j] {
			s.floor[j] = s.level[j]
		} else {
			s.floor[j] *= groupFloorRise
		}
	}
	s.started = true

	// How far a group stands out is the sum of how far each of its beams does over its own floor.
	for j := range s.stand {
		s.stand[j] = s.level[j] / max(s.floor[j], 1e-12)
	}
	best, bestStand := 0, float32(-1)
	for k := range s.g.Beams {
		if v := s.standing(k); v > bestStand {
			best, bestStand = k, v
		}
	}

	if s.holding || best == s.using || bestStand < groupMargin*s.standing(s.using) {
		s.held = 0
		return
	}
	if best != s.winning {
		s.winning, s.held = best, 0
	}
	if s.held++; s.held >= groupHoldFrames {
		s.using, s.held = best, 0
	}
}

// standing is how far group k stands out over its room.
func (s *groups) standing(k int) float32 {
	var v float32
	for i := range s.g.group {
		v += s.stand[(k+i)%s.g.Beams]
	}
	return v
}

// merge sums the bands of the group listened to into out.
func (s *groups) merge(beams, out []complex64) {
	n := s.g.Bands
	clear(out[:n])
	for i := range s.g.group {
		j := (s.using + i) % s.g.Beams
		for band, v := range beams[j*n : (j+1)*n] {
			out[band] += v
		}
	}
}

// center is the middle beam of the group listened to.
func (s *groups) center() int { return (s.using + s.g.group/2) % s.g.Beams }
