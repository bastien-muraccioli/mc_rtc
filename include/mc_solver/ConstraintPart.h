/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_solver/api.h>

#include <mc_rtc/Configuration.h>

namespace mc_solver
{

/** Part of a constraint set (e.g. the joint position limits of the kinematics constraint) that can be disabled or
 * given a priority level (TVM backend only)
 *
 * The priority level is the level of the part in the problem: 0 is the highest priority. With the weighted scheme of
 * the TVM backend (default), level 0 is solved as hard constraints and the levels >= 1 are approximated with weights,
 * where an inequality part (joint limits...) with a priority > 0 is a soft constraint: it can be violated (with a
 * penalty, see TVMQPSolver::softConstraints) instead of making the problem infeasible. With the hierarchical
 * scheme every level is solved in the null space of the levels above (see TVMQPSolver::Scheme).
 */
struct MC_SOLVER_DLLAPI ConstraintPart
{
  /** False: the part is not added to the problem */
  bool enabled = true;
  /** Priority level of the part in the problem */
  int priority = 0;

  /** True if the part keeps its default settings */
  inline bool isDefault() const noexcept { return enabled && priority == 0; }

  /** Load from a configuration entry: either a boolean (enabled) or an object { enabled: bool, priority: int }
   *
   * \throws if the priority is negative
   */
  void load(const mc_rtc::Configuration & config);

  /** Load the entry \p name of \p config if it exists, returns true if it does */
  bool load(const mc_rtc::Configuration & config, const std::string & name);
};

} // namespace mc_solver
