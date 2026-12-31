#ifndef CANOPY__OBJECTS__EXISTENCE_BELIEF_HPP_
#define CANOPY__OBJECTS__EXISTENCE_BELIEF_HPP_

/**
 * @file existence_belief.hpp
 * @brief How sure the map is that an object is still there: the persistence filter.
 *
 * Rosen, Mason and Leonard, "Towards Lifelong Feature-Based Mapping in Semi-Static
 * Environments" (ICRA 2016), with a survival prior of two parts: an exponential one for things that
 * get moved, and a share of them that stays for good. It is taken anew from each look on, so the
 * filter needs only the probability at its last update and that update's time: each detection or
 * absence is a Bayes update on the prior decayed to its stamp, in constant time and memory.
 */

namespace canopy
{

/// How long an object of a label tends to stay put.
struct SurvivalPrior
{
    double mean_life_s = 259200.0;  ///< Of a thing, going by how many are moved at first: 72 h.
    double staying     = 0.35;      ///< The share that never is, however long nobody looks.

    friend bool operator==(const SurvivalPrior&, const SurvivalPrior&) = default;
};

/// What one source's detection or absence is worth.
struct SensorReliability
{
    double p_miss  = 0.1;   ///< Probability the source misses an object that is there.
    double p_false = 0.05;  ///< Probability it reports one that is not.
};

/**
 * @class ExistenceBelief
 * @brief The probability that an object still exists, from its detections, its absences and the
 *        time since.
 * @details Starts certain at the stamp of the first sighting and decays towards the prior's staying
 * share while nothing is seen. A detection raises it, an absence lowers it, each by the source's
 * reliability.
 */
class ExistenceBelief
{
public:
    /// Certain at time 0, under the default prior: a placeholder until the first sighting.
    ExistenceBelief() = default;

    /**
     * @param prior   How long things of this kind stay put.
     * @param created The first sighting's stamp, s.
     */
    ExistenceBelief(SurvivalPrior prior, double created);

    /**
     * @brief Takes in one look at the object's place.
     * @details Looks older than the last update count at the last update's time: sources arrive
     * a little out of order, and the filter cannot go back.
     *
     * @param stamp       When the look was taken, s.
     * @param detected    Whether the object was seen, rather than looked through.
     * @param reliability What the looking source's answers are worth.
     */
    void observe(double stamp, bool detected, SensorReliability reliability);

    /// Lowers the belief to at most @p most as of @p now, s, on something other than a look: it
    /// counts as no absence.
    void doubt(double most, double now);

    /// The probability the object exists at @p now, s; times before the last update read as it.
    [[nodiscard]] double probability(double now) const;

    /// The stamp of the last detection, s.
    [[nodiscard]] double lastDetected() const { return last_detected_; }

    /// The stamp of the last absence, s; before the first sighting when there was none.
    [[nodiscard]] double lastAbsent() const { return last_absent_; }

    /// Whether a look has found it gone since it was last detected.
    [[nodiscard]] bool missedSinceDetected() const { return last_absent_ > last_detected_; }
    /// The stamp of the first of the looks that have found it gone since it was last detected, s;
    /// of no meaning when none has.
    [[nodiscard]] double firstAbsent() const { return first_absent_; }
    /// The looks that have found it gone since it was last detected. Not saved: a restored belief
    /// counts one if any had.
    [[nodiscard]] int missesSinceDetected() const { return misses_since_detected_; }

    /// The prior it decays by.
    [[nodiscard]] const SurvivalPrior& prior() const { return prior_; }

    /// Takes another prior from here on, as when the object's label settles.
    void setPrior(SurvivalPrior prior) { prior_ = prior; }

    /// The belief as saved: probability and time of the last update, and of the last detection
    /// and absence.
    struct State
    {
        double probability   = 1.0;
        double updated       = 0.0;   ///< s.
        double last_detected = 0.0;   ///< s.
        double last_absent   = -1.0;  ///< s; before the first sighting when there was none.
        /// The first absence since last_detected, s; last_absent when it is not known.
        double first_absent = -1.0;
    };
    [[nodiscard]] State state() const
    {
        return { .probability   = probability_,
                 .updated       = updated_,
                 .last_detected = last_detected_,
                 .last_absent   = last_absent_,
                 .first_absent  = first_absent_ };
    }
    /// A belief as saved, under @p prior.
    [[nodiscard]] static ExistenceBelief restored(SurvivalPrior prior, State state);

    friend bool operator==(const ExistenceBelief&, const ExistenceBelief&) = default;

private:
    SurvivalPrior prior_;
    double        probability_           = 1.0;
    double        updated_               = 0.0;   // s.
    double        last_detected_         = 0.0;   // s.
    double        last_absent_           = -1.0;  // s.
    double        first_absent_          = -1.0;  // Since last_detected_, s.
    int           misses_since_detected_ = 0;
};

}  // namespace canopy

#endif  // CANOPY__OBJECTS__EXISTENCE_BELIEF_HPP_
