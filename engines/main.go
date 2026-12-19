// Command engines audits clipped importance estimates and missing coverage.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
)

type Record struct {
	Cluster         string
	Logging, Target []float64
	Action          *int
	Reward          *float64
}
type Input struct{ Log []Record }
type Sample struct {
	Session        string
	Weight, Reward float64
}
type Stratum struct {
	N                      int
	Weighted, Mass, Square float64
}
type Diagnostic struct {
	Cap         float64    `json:"clip_at"`
	Estimate    float64    `json:"estimate"`
	Normalized  *float64   `json:"self_normalized"`
	ESS         float64    `json:"effective_size"`
	MissingMass float64    `json:"unsupported_target_mass"`
	ClippedMass float64    `json:"clipped_target_mass"`
	Bound       [2]float64 `json:"bias_adjusted_endpoints"`
	SE          *float64   `json:"cluster_jackknife_se"`
	Influence   string     `json:"most_influential_session,omitempty"`
	Shift       float64    `json:"largest_leave_out_change"`
}
type Report struct {
	Count        int          `json:"decisions"`
	ClusterCount int          `json:"sessions"`
	Cases        []Diagnostic `json:"sensitivity"`
}

func probability(x []float64) bool {
	var sum float64
	for _, p := range x {
		if !(p >= 0 && p <= 1) {
			return false
		}
		sum += p
	}
	return math.Abs(sum-1) < 1e-10
}
func validate(log []Record, lo, hi float64) error {
	if len(log) == 0 || !(lo < hi) || math.IsInf(hi-lo, 0) {
		return errors.New("need decisions and finite increasing reward bounds")
	}
	for i, row := range log {
		if len(row.Logging) < 2 || len(row.Target) != len(row.Logging) || len(row.Logging) != len(log[0].Logging) || !probability(row.Logging) || !probability(row.Target) {
			return fmt.Errorf("invalid action distribution at row %d", i)
		}
		if row.Action == nil || *row.Action < 0 || *row.Action >= len(row.Logging) || row.Logging[*row.Action] == 0 {
			return fmt.Errorf("invalid logged action at row %d", i)
		}
		if row.Reward == nil || !(*row.Reward >= lo && *row.Reward <= hi) || row.Cluster == "" {
			return fmt.Errorf("invalid reward or session at row %d", i)
		}
	}
	return nil
}

// The target mass excluded by clipping is calculated over every action,
// including the ones absent from the log for this context.
func deficits(row Record, cap float64) (missing, clipped float64) {
	for i, p := range row.Logging {
		if p == 0 {
			missing += row.Target[i]
		} else {
			clipped += math.Max(row.Target[i]-cap*p, 0)
		}
	}
	return
}
func (s *Stratum) observe(x Sample) {
	s.N++
	s.Weighted += x.Weight * x.Reward
	s.Mass += x.Weight
	s.Square += x.Weight * x.Weight
}
func evaluate(log []Record, cap, lo, hi float64) (Diagnostic, error) {
	d := Diagnostic{Cap: cap}
	if !(cap > 0 && cap <= 1e12) {
		return d, errors.New("clip threshold must lie in (0, 1e12]")
	}
	groups := map[string]Stratum{}
	var total Stratum
	for _, row := range log {
		p := *row.Action
		w := math.Min(row.Target[p]/row.Logging[p], cap)
		point := Sample{row.Cluster, w, *row.Reward}
		group := groups[point.Session]
		group.observe(point)
		groups[point.Session] = group
		total.observe(point)
		m, c := deficits(row, cap)
		d.MissingMass += m / float64(len(log))
		d.ClippedMass += c / float64(len(log))
	}
	d.Estimate = total.Weighted / float64(total.N)
	gap := d.MissingMass + d.ClippedMass
	d.Bound = [2]float64{d.Estimate + lo*gap, d.Estimate + hi*gap}
	if total.Mass > 0 {
		estimate := total.Weighted / total.Mass
		d.Normalized = &estimate
	}
	if total.Square > 0 {
		d.ESS = total.Mass * total.Mass / total.Square
	}
	if len(groups) < 2 {
		return d, nil
	}
	keys := make([]string, 0, len(groups))
	for k := range groups {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var mean, m2 float64
	for i, k := range keys {
		group := groups[k]
		deleted := (total.Weighted - group.Weighted) / float64(total.N-group.N)
		if diff := deleted - d.Estimate; math.Abs(diff) > math.Abs(d.Shift) {
			d.Influence = k
			d.Shift = diff
		}
		delta := deleted - mean
		mean += delta / float64(i+1)
		m2 += delta * (deleted - mean)
	}
	se := math.Sqrt(math.Max(0, m2) * float64(len(groups)-1) / float64(len(groups)))
	d.SE = &se
	return d, nil
}
func study(log []Record, caps []float64, lo, hi float64) (Report, error) {
	if err := validate(log, lo, hi); err != nil {
		return Report{}, err
	}
	if len(caps) == 0 || len(caps) > 100 {
		return Report{}, errors.New("choose 1 to 100 thresholds")
	}
	groups := map[string]bool{}
	for _, row := range log {
		groups[row.Cluster] = true
	}
	report := Report{Count: len(log), ClusterCount: len(groups)}
	for _, cap := range caps {
		result, err := evaluate(log, cap, lo, hi)
		if err != nil {
			return Report{}, err
		}
		report.Cases = append(report.Cases, result)
	}
	return report, nil
}
func run() error {
	raw := flag.String("caps", "0.5,1,2,5,10,100", "comma-separated clipping thresholds")
	lo := flag.Float64("lower", 0, "lower reward bound")
	hi := flag.Float64("upper", 1, "upper reward bound")
	flag.Parse()
	var caps []float64
	for _, part := range strings.Split(*raw, ",") {
		cap, err := strconv.ParseFloat(strings.TrimSpace(part), 64)
		if err != nil {
			return err
		}
		caps = append(caps, cap)
	}
	var data Input
	if err := json.NewDecoder(os.Stdin).Decode(&data); err != nil {
		return err
	}
	report, err := study(data.Log, caps, *lo, *hi)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
