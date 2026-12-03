/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tvm/api.h>

#include <mc_rbdyn/fwd.h>

#include <tvm/function/abstract/LinearFunction.h>

#include <RBDyn/Jacobian.h>

#include <SpaceVecAlg/SpaceVecAlg>

namespace mc_tvm
{

/** Implement the equation of motion for a given robot.
 *
 * It can be given contacts that will be integrated into the equation of
 * motion (\see DynamicFunction::addContact).
 *
 * With external torques compensation and contact force offsets the equation is
 *
 *   \f[ H \ddot{q} + C - \tau_{ext} - \sum_c J_c^T (F_c - \hat{F}_c) = \tau \f]
 *
 * where \f$F_c\f$ is the contact force variable (on which the friction cones apply) and \f$\hat{F}_c\f$ the
 * contact force offset (\see DynamicFunction::contactForceOffset). When \f$\tau_{ext}\f$ is an observed external
 * torque (e.g. a generalized momentum observer), it already contains the contact forces currently applied
 * \f$J_c^T \hat{F}_c\f$: giving their estimate as offset keeps the whole \f$\tau_{ext}\f$ (model error
 * correction) in the equation of motion while \f$F_c\f$ remains the total contact force, so that the friction
 * cones apply to the total force and not to its change. The offset is zero by default.
 *
 * It manages the force variables related to these contacts.
 *
 * Notably, it does not take care of enforcing Newton 3rd law of motion when
 * two actuated robots are in contact.
 *
 */
struct MC_TVM_DLLAPI DynamicFunction : public tvm::function::abstract::LinearFunction
{
public:
  using Output = tvm::function::abstract::LinearFunction::Output;
  DISABLE_OUTPUTS(Output::JDot)
  SET_UPDATES(DynamicFunction, Jacobian, B)

  /** Construct the equation of motion for a given robot
   *
   * \param robot Robot for which the equation of motion is built
   *
   * \param compensateExternalForces If true, subtract the estimated (or
   * compensation) external torques from the equation of motion
   *
   * \param real If true, the mass matrix (H) and non-linear effect vector (C)
   * used in the equation of motion are evaluated on \p robot's associated
   * real robot state (\see mc_rbdyn::Robot::realRobot) instead of \p robot's
   * own (control) state.
   *
   * \note The tau/alphaD variables solved for remain those of \p robot (the
   * control robot), as do the contact Jacobians and the external/compensation
   * torques used when \p compensateExternalForces is true.
   *
   * \throws If \p real is true and \p robot has no associated real robot set
   * (\see mc_rbdyn::Robot::hasRealRobot)
   */
  DynamicFunction(const mc_rbdyn::Robot & robot, bool compensateExternalForces = true, bool real = false);

  /** Add a contact to the function
   *
   * This adds forces variables for every contact point belonging to the
   * robot of this dynamic function.
   *
   * \param frame Contact frame
   *
   * \param points Contact points in the frame's parent body's frame
   *
   * \param dir Contact direction
   *
   * Returns the force variables that were created by this contact
   */
  const tvm::VariableVector & addContact(const mc_rbdyn::RobotFrame & frame,
                                         std::vector<sva::PTransformd> points,
                                         double dir);

  /** Removes the contact associated to the given frame
   *
   * \param frame Contact frame
   */
  void removeContact(const mc_rbdyn::RobotFrame & frame);

  /** Returns the contact force at the given contact frame
   *
   * \param f Contact frame
   *
   * \throws If no contact has been added with that frame
   */
  sva::ForceVecd contactForce(const mc_rbdyn::RobotFrame & f) const;

  /** Set the contact force offset of the contact at the given frame
   *
   * The equation of motion uses \f$J_c^T (F_c - \hat{F}_c)\f$ (\see DynamicFunction). It is reset to zero when the
   * contact is removed.
   *
   * \param frame Contact frame
   *
   * \param offset Offset with the sign convention of the contact force variables (for a robot that is the first
   * robot of the contact: wrench exerted on the robot by the environment), expressed in \p frame at its origin
   *
   * \returns False if there is no contact at that frame (the offset is ignored)
   */
  bool contactForceOffset(const mc_rbdyn::RobotFrame & frame, const sva::ForceVecd & offset);

  /** Returns the contact force offset at the given contact frame (zero if there is no contact at that frame) */
  sva::ForceVecd contactForceOffset(const mc_rbdyn::RobotFrame & frame) const;

  /** Returns the torque of the contact force offsets: \f$\sum_c J_c^T \hat{F}_c\f$ */
  const Eigen::VectorXd & contactOffsetTorque() const { return contactOffsetTorque_; }

  /** Returns the torque part of the contact forces */
  const Eigen::VectorXd & contactTorque() const { return contactTorque_; }

  /** Returns the stacked Jacobian of all contact points
   *
   * \returns A matrix of size (3 * n_contact_points, nDof)
   */
  Eigen::MatrixXd stackedContactJacobian();

protected:
  void updateb();

  const mc_rbdyn::Robot & robot_;
  const bool compensateExternalForces_;
  /** If true, H and C are evaluated on the real robot's state (\see DynamicFunction::DynamicFunction) */
  const bool real_;
  Eigen::VectorXd contactTorque_;
  /** Torque of the contact force offsets, computed with the contact Jacobians (Update::Jacobian) */
  Eigen::VectorXd contactOffsetTorque_;

  /** Holds data for the force part of the motion equation */
  struct ForceContact
  {
    /** Constructor */
    ForceContact(const mc_rbdyn::RobotFrame & frame, std::vector<sva::PTransformd> points, double dir);

    /** Update jacobians */
    void updateJacobians(DynamicFunction & parent);

    /** Compute the contact force */
    sva::ForceVecd force() const;

    /** Associated frame */
    mc_rbdyn::ConstRobotFramePtr frame_;

    /** Force associated to a contact */
    tvm::VariableVector forces_;

    /** Contact points */
    std::vector<sva::PTransformd> points_;

    /** Contact direction */
    double dir_;

    /** Contact force offset, in frame_ at its origin */
    sva::ForceVecd offset_ = sva::ForceVecd::Zero();

    /** RBDyn jacobian */
    rbd::Jacobian jac_;
    /** RBDyn jacobian blocks */
    rbd::Blocks blocks_;

    /** Used for intermediate Jacobian computation */
    Eigen::MatrixXd force_jac_;
    Eigen::MatrixXd full_jac_;
    /** Full body Jacobian (6 x nDof), used for the offset */
    Eigen::MatrixXd body_full_jac_;
  };
  std::vector<ForceContact> contacts_;

  std::vector<ForceContact>::const_iterator findContact(const mc_rbdyn::RobotFrame & frame) const;
  std::vector<ForceContact>::iterator findContact(const mc_rbdyn::RobotFrame & frame);

  void updateJacobian();
};

using DynamicFunctionPtr = std::shared_ptr<DynamicFunction>;

} // namespace mc_tvm
