package main

import (
	"math"
	"testing"
)

func row(session string, action int, r float64) Record {
	return Record{session, []float64{.5, .5}, []float64{.25, .75}, &action, &r}
}
func TestClipping(t *testing.T) {
	x := []Record{row("a", 0, 0), row("b", 1, 1)}
	r, err := study(x, []float64{1, 2}, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	first, last := r.Cases[0], r.Cases[1]
	if first.Estimate != .5 || first.ClippedMass != .25 || first.Bound != [2]float64{.5, .75} || last.ClippedMass != 0 || last.Estimate != .75 {
		t.Fatal(r)
	}
	if *last.SE != .75 {
		t.Fatal(last)
	}
}
func TestMissingCoverage(t *testing.T) {
	x := row("a", 0, -1)
	x.Logging = []float64{1, 0}
	x.Target = []float64{0, 1}
	r, err := study([]Record{x}, []float64{8}, -1, 2)
	if err != nil {
		t.Fatal(err)
	}
	d := r.Cases[0]
	if d.Bound != [2]float64{-1, 2} || d.Normalized != nil || d.SE != nil || d.MissingMass != 1 {
		t.Fatal(d)
	}
}
func TestConservation(t *testing.T) {
	for _, c := range []float64{.1, .5, 1, 1.3, 1e5} {
		x := row("a", 0, 1)
		m, k := deficits(x, c)
		mass := m + k
		for i, p := range x.Logging {
			mass += p * math.Min(c, x.Target[i]/p)
		}
		if math.Abs(mass-1) > 1e-12 {
			t.Fatal(mass)
		}
	}
}
func TestMalformed(t *testing.T) {
	x := row("a", 0, 1)
	x.Action = nil
	if err := validate([]Record{x}, 0, 1); err == nil {
		t.Fatal("missing action accepted")
	}
	y := row("a", 0, 2)
	if err := validate([]Record{y}, 0, 1); err == nil {
		t.Fatal("reward out of range")
	}
}
