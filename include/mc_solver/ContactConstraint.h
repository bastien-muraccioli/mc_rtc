/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_solver/ConstraintSet.h>

#include <mc_rtc/void_ptr.h>

#include <Tasks/QPContactConstr.h>

namespace mc_solver
{

/** \class ContactConstraint
 *
 * Handle geometric constraints on contacts
 */
struct MC_SOLVER_DLLAPI ContactConstraint : public ConstraintSet
{
public:
  /** This enum list the possible types of ContactConstr, see Tasks
   * documentation for mathematical details on each of them
   */
  enum class ContactType
  {
    /** Acceleration constraint */
    Acceleration = 0,
    /** Velocity constraint */
    Velocity = 1,
    /** Position constraint */
    Position = 2
  };

public:
  /** Constructor
   *
   * \param timeStep Solver timestep
   *
   * \param contactType Enable different geometric constraint
   *
   */
  ContactConstraint(double timeStep, ContactType contactType = ContactType::Velocity);

  /** Constructor with a soft geometric contact constraint (TVM backend only)
   *
   * \param timeStep Solver timestep
   *
   * \param contactType Enable different geometric constraint
   *
   * \param weight If strictly positive, the geometric contact constraint of every contact (zero relative
   * acceleration/velocity/position of the contact frames) is a task of this weight, solved in the least-squares sense
   * with the other tasks, instead of a hard constraint. The friction cones of the contact forces stay hard
   * constraints. Zero or negative: hard constraint (default)
   */
  ContactConstraint(double timeStep, ContactType contactType, double weight);

  /** Implementation of mc_solver::ConstraintSet::addToSolver */
  void addToSolverImpl(QPSolver & solver) override;

  /** Implementation of mc_solver::ConstraintSet::removeFromSolver */
  void removeFromSolverImpl(QPSolver & solver) override;

  /** Returns the underlying constraint in the Tasks backend
   *
   * \throws If the backend is not Tasks backend
   */
  tasks::qp::ContactConstr * contactConstr();

  /** Returns the contact type for this constraint */
  ContactType contactType() const noexcept { return contactType_; }

  /** Weight of the geometric contact constraint (TVM backend), hard constraint if not strictly positive */
  double weight() const noexcept { return weight_; }

  /** True if the geometric contact constraint is a task (weight() > 0) */
  bool soft() const noexcept { return weight_ > 0; }

  /** Priority level of the geometric contact constraint in the problem (TVM backend only)
   *
   * Default: 0 for a hard constraint, 1 for a soft constraint (weight() > 0). The friction cones of the contact forces
   * always stay at level 0
   */
  int priority() const noexcept { return priority_ >= 0 ? priority_ : (soft() ? 1 : 0); }

  /** Set the priority level of the geometric contact constraint (TVM backend only)
   *
   * Only the contacts added to the solver after this call are affected, it should be called before the constraint is
   * added to the solver. With the weighted scheme of the TVM solver, the weight() is used for the levels >= 1
   *
   * \throws if the priority is negative
   */
  void priority(int priority);

private:
  /** Holds the contact constraint implementation
   *
   * In Tasks backend:
   * - tasks::qp::ContactConstr
   *
   * No-op in TVM backend
   */
  mc_rtc::void_ptr constraint_;
  ContactType contactType_;
  double weight_ = 0.0;
  /** Priority level, < 0: default (see priority()) */
  int priority_ = -1;
};

} // namespace mc_solver
