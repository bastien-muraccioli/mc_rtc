/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_rbdyn/Robots.h>
#include <mc_solver/ConstraintPart.h>
#include <mc_solver/ConstraintSet.h>

#include <mc_rtc/void_ptr.h>

namespace mc_solver
{

/** \class KinematicsConstraint
 * Holds kinematic constraints (joint limits) for the robot
 */

struct MC_SOLVER_DLLAPI KinematicsConstraint : public ConstraintSet
{
public:
  /** Regular constraint constructor
   * Builds a regular joint limits constraint, prefer a damped joint limits
   * constraint in general
   * See tasks::qp::JointLimitsConstr for detail
   * \param robots The robots including the robot affected by this constraint
   * \param robotIndex The index of the robot affected by this constraint
   * \param timeStep Solver timestep
   */
  KinematicsConstraint(const mc_rbdyn::Robots & robots, unsigned int robotIndex, double timeStep);

  /** Damped constraint constructor
   * Builds a damped joint limits constraint
   * See tasks::qp::DamperJointLimitsConstr documentation for detail
   * \param robots The robots including the robot affected by this constraint
   * \param robotIndex The index of the robot affected by this constraint
   * \param timeStep Solver timestep
   * \param damper Value of the damper {interaction distance, safety distance,
   * offset}
   * \param velocityPercent Maximum joint velocity percentage, 0.5 is advised
   */
  KinematicsConstraint(const mc_rbdyn::Robots & robots,
                       unsigned int robotIndex,
                       double timeStep,
                       const std::array<double, 3> & damper,
                       double velocityPercent = 0.5);

  /** CBF constraint constructor
   * Builds a CBF joint limits constraint, see Safe Execution of RL Policies via Acceleration-based CBF-QP Constraint
   * Enforcement for Real-World Robotic Deployments, B.Muraccioli et al. (2026)
   * \param robots The robots including the robot affected by this constraint
   * \param robotIndex The index of the robot affected by this constraint
   * \param damperSecond Value of the damper {interaction distance, safety distance,
   * offset, amortization margin}
   * \param velocityPercent Maximum joint velocity percentage, 0.5 is advised
   * \param activateConstraints If true, the constraint is activated
   */
  KinematicsConstraint(const mc_rbdyn::Robots & robots,
                       unsigned int robotIndex,
                       const std::array<double, 5> & damperSecond,
                       double velocityPercent = 0.5,
                       bool activateConstraints = true);

  /** Parts of the constraint that can be disabled or given a priority level (TVM backend only, see ConstraintPart) */
  struct Parts
  {
    /** Joint position limits (velocity damper) */
    ConstraintPart position;
    /** Joint velocity limits */
    ConstraintPart velocity;
    /** Joint acceleration limits */
    ConstraintPart acceleration;
    /** Joint jerk limits */
    ConstraintPart jerk;
  };

  /** Parts of the constraint */
  inline const Parts & parts() const noexcept { return parts_; }

  /** Set the parts of the constraint
   *
   * Takes effect when the constraint is added to the solver: set them before adding it (or remove and add it again).
   * The mimic joints constraints always stay at priority level 0.
   */
  void parts(const Parts & parts);

  /** Load the optional settings of the constraint (TVM backend only) from a configuration: the parts position,
   * velocity, acceleration and jerk, each either a boolean (enabled) or an object { enabled: bool, priority: int }
   *
   * With the Tasks backend, these settings are ignored with a warning.
   */
  virtual void configure(const mc_rtc::Configuration & config);

protected:
  Parts parts_;
  /** Warn (once) that the parts settings are ignored with the Tasks backend */
  void warnTasksBackendParts(const char * name, bool nonDefault);
  bool tasksBackendWarned_ = false;

  /** Implementation of mc_solver::ConstraintSet::addToSolver */
  void addToSolverImpl(mc_solver::QPSolver & solver) override;
  /** Implementation of mc_solver::ConstraintSet::removeFromSolver */
  void removeFromSolverImpl(mc_solver::QPSolver & solver) override;
  /** Holds the constraint implementation
   *
   * In Tasks backend:
   * - tasks::qp::JointLimitsConstr for non-damped constraint
   * - tasks::qp::DampedJointLimitsConstr for damped-constraint
   *
   * In TVM backend:
   * - internal implementation
   *
   * The deleter carries the initial type of the constraint
   */
  mc_rtc::void_ptr constraint_;
  bool activateConstraints_ = true;
};

} // namespace mc_solver
