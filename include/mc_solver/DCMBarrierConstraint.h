/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_solver/ConstraintSet.h>

#include <mc_tvm/DCMBarrierFunction.h>
#include <mc_tvm/TorqueDCMBarrierFunction.h>

#include <tvm/ControlProblem.h>

namespace mc_solver
{

/** Keep the DCM (capture point) of a robot in a support polygon with a control barrier function (TVM backend only).
 *
 * \see mc_tvm::DCMBarrierFunction. The support polygon and the LIPM frequency are set by the user at every iteration
 * (typically from the active contacts); without a polygon the constraint is inactive.
 *
 * Two contact models:
 * - acceleration (default constructor): the barrier is written on qdd, the CoM acceleration is changed through the
 *   contact force variables of the problem, so the robot must have contacts in the solver (mc_tvm::DCMBarrierFunction)
 * - implicit (constructor with contact frames): the barrier is written on tau with the contact-consistent dynamics of
 *   the selected contact frames (mc_tvm::TorqueDCMBarrierFunction): no contact is needed in the solver, whose
 *   dynamics stay free-floating, and the torques are only changed when the barrier is active
 *
 * With a strictly positive weight the barrier is soft: each row is relaxed by a slack \f$s \geq 0\f$ minimized in a
 * task of that weight, so the barrier can never make the problem infeasible (e.g. when the DCM is already outside of
 * the polygon, where no admissible contact force can bring it back). Otherwise it is a hard constraint.
 */
struct MC_SOLVER_DLLAPI DCMBarrierConstraint : public ConstraintSet
{
  /** Constructor
   *
   * \param robots Robots in the solver
   *
   * \param robotIndex Index of the constrained robot
   *
   * \param gamma CBF gain [1/s]
   *
   * \param weight Weight of the slack task (soft barrier), hard barrier if not strictly positive
   *
   * \param maxEdges Maximum number of edges of the support polygon
   */
  DCMBarrierConstraint(const mc_rbdyn::Robots & robots,
                       unsigned int robotIndex,
                       double gamma = 5.0,
                       double weight = 1e7,
                       int maxEdges = 8);

  /** Constructor for the implicit contact model
   *
   * \param contactFrames Frames that can be in contact (rigid 6D contacts), selected with activeContacts()
   */
  DCMBarrierConstraint(const mc_rbdyn::Robots & robots,
                       unsigned int robotIndex,
                       const std::vector<const mc_rbdyn::RobotFrame *> & contactFrames,
                       double gamma = 5.0,
                       double weight = 1e7,
                       int maxEdges = 8);

  /** Implicit contact model: select the contact frames in contact (no effect with the acceleration model) */
  void activeContacts(const std::vector<bool> & active);

  /** Implicit contact model: world vertical contact forces already in tau_ext (see TorqueDCMBarrierFunction) */
  void normalForceOffsets(const Eigen::VectorXd & fz);

  /** Implicit contact model: reference torque of the unilaterality rows, kept by pointer (nullptr: none) */
  void referenceTorque(const Eigen::VectorXd * tau);

  /** Implicit contact model: predicted total normal forces for the torques of the last solution */
  Eigen::VectorXd predictedNormalForces() const;

  /** True for the implicit contact model */
  bool implicitContacts() const noexcept { return torqueFunction_ != nullptr; }

  /** Current horizontal DCM */
  Eigen::Vector2d dcm() const;

  /** Smallest barrier value (< 0 outside of the polygon), 0 if inactive */
  double minMargin() const;

  /** Implicit contact model: CoM acceleration predicted for the torques of the last solution (zero otherwise) */
  Eigen::Vector3d predictedCoMAcceleration() const;
  /** Set the support polygon (horizontal, world frame, counter-clockwise) and the LIPM frequency omega > 0 */
  void supportPolygon(const std::vector<Eigen::Vector2d> & vertices, double omega);

  /** Disable the barrier until the next supportPolygon() */
  void disable();

  /** True if the barrier is active */
  bool active() const noexcept { return torqueFunction_ ? torqueFunction_->active() : function_->active(); }

  /** CBF gain */
  void gamma(double g) noexcept
  {
    if(torqueFunction_) { torqueFunction_->gamma(g); }
    else
    {
      function_->gamma(g);
    }
  }
  double gamma() const noexcept { return torqueFunction_ ? torqueFunction_->gamma() : function_->gamma(); }

  /** Weight of the slack task (only for a soft barrier, the soft/hard choice is made at construction) */
  void weight(double w);
  double weight() const noexcept { return weight_; }
  bool soft() const noexcept { return slack_ != nullptr; }

  /** Current slack values (zero for a hard barrier) */
  Eigen::VectorXd slack() const;

protected:
  void addToSolverImpl(QPSolver & solver) override;
  void removeFromSolverImpl(QPSolver & solver) override;

  double weight_;
  const mc_rbdyn::Robot * robot_ = nullptr;
  tvm::VariablePtr slack_;
  mc_tvm::DCMBarrierFunctionPtr function_; // acceleration model
  mc_tvm::TorqueDCMBarrierFunctionPtr torqueFunction_; // implicit contact model
  tvm::function::abstract::LinearFunction & linearFunction() const;
  tvm::TaskWithRequirementsPtr barrier_;
  tvm::TaskWithRequirementsPtr slackBound_;
  tvm::TaskWithRequirementsPtr slackTask_;
};

} // namespace mc_solver
