/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tvm/CoM.h>
#include <mc_tvm/api.h>

#include <mc_rbdyn/fwd.h>

#include <tvm/function/abstract/LinearFunction.h>

namespace mc_tvm
{

/** DCM (capture point) control barrier function written on the joint torques, with an implicit contact model.
 *
 * Same barrier as DCMBarrierFunction (\f$h_i = n_i^T \xi - o_i\f$, \f$\dot{h}_i + \gamma h_i \geq 0\f$), but the CoM
 * acceleration is predicted from the torques with the contact-consistent dynamics of the given contact frames instead
 * of contact force variables of the problem: the problem itself has no contact (its dynamics stay free-floating), and
 * the torques are only changed when the barrier is active.
 *
 * With the contact Jacobians \f$J_c\f$ (6 rows per contact, rigid flat contact), \f$h = C - \tau_{ext}\f$ and
 * \f$\Lambda_c = (J_c M^{-1} J_c^T)^{-1}\f$, the contact forces that keep the contacts fixed are
 * \f$f = -\Lambda_c (J_c M^{-1} (\tau - h) + \dot{J}_c \dot{q})\f$, hence
 *
 *   \f[ \ddot{q} = (M^{-1} - M^{-1} J_c^T \Lambda_c J_c M^{-1}) (\tau - h) - M^{-1} J_c^T \Lambda_c \dot{J}_c \dot{q},
 *   \qquad \ddot{c} = J_{com} \ddot{q} + \dot{J}_{com} \dot{q} = A \tau + a \f]
 *
 * The components of \f$\tau_{ext}\f$ in the range of \f$J_c^T\f$ (the contact forces it already contains) do not
 * change \f$\ddot{q}\f$: the observed external torques can be used as they are.
 *
 * The function is \f$\frac{1}{\omega} n_i^T A \tau + n_i^T (\frac{a}{\omega} + \dot{c}) + \gamma h_i + s_i\f$, to be
 * constrained \f$\geq 0\f$ (optional slack \f$s \geq 0\f$). It is inactive without contact or support polygon.
 *
 * Unilaterality: the same model gives the contact forces, affine in the torques (in addition to the contact forces
 * already in \f$\tau_{ext}\f$, given as normal force offsets). One more row per contact frame keeps the total normal
 * force above \f$\min(0, f_z(\tau_{ref}))\f$: a correction of the reference torque (e.g. of an RL policy) cannot
 * make a foot pull on the ground, while the reference torque itself may unload it. Friction and CoP limits are not
 * enforced. Rows: [maxEdges barrier rows, one unilaterality row per contact frame].
 */
struct MC_TVM_DLLAPI TorqueDCMBarrierFunction : public tvm::function::abstract::LinearFunction
{
public:
  using Output = tvm::function::abstract::LinearFunction::Output;
  DISABLE_OUTPUTS(Output::JDot)
  SET_UPDATES(TorqueDCMBarrierFunction, Jacobian, B)

  /** Constructor
   *
   * \param robot Robot whose DCM is constrained
   *
   * \param contactFrames Frames that can be in contact (rigid 6D contacts), selected with activeContacts()
   *
   * \param maxEdges Maximum number of edges of the support polygon
   *
   * \param slack Slack variable (size maxEdges + number of contact frames) relaxing the barrier, nullptr: hard
   */
  TorqueDCMBarrierFunction(const mc_rbdyn::Robot & robot,
                           const std::vector<const mc_rbdyn::RobotFrame *> & contactFrames,
                           int maxEdges,
                           tvm::VariablePtr slack = nullptr);

  /** Select the frames in contact (same size as contactFrames) */
  void activeContacts(const std::vector<bool> & active);

  /** World vertical contact forces already in tau_ext, one per contact frame (unilaterality rows) */
  void normalForceOffsets(const Eigen::VectorXd & fz);

  /** Reference torque (full dof vector, kept by pointer, read at every update), nullptr: 0 is the lower bound */
  void referenceTorque(const Eigen::VectorXd * tau) noexcept { referenceTorque_ = tau; }

  /** Total normal forces predicted by the contact model for the given torques (last update, 0 for inactive frames) */
  Eigen::VectorXd predictedNormalForces(const Eigen::VectorXd & tau) const;

  /** Set the support polygon (horizontal, world frame), vertices in counter-clockwise order (< 3: disabled) */
  void supportPolygon(const std::vector<Eigen::Vector2d> & vertices);

  /** Disable the barrier (all rows inactive) */
  void disable();

  /** True if the barrier is active (support polygon and at least one contact) */
  bool active() const noexcept;

  void omega(double w);
  double omega() const noexcept { return omega_; }
  void gamma(double g) noexcept { gamma_ = g; }
  double gamma() const noexcept { return gamma_; }

  /** Current horizontal DCM */
  Eigen::Vector2d dcm() const;

  /** Smallest barrier value (distance of the DCM to the closest edge, < 0 outside), 0 if inactive */
  double minMargin() const;

  /** CoM acceleration predicted by the contact model for the given torques (last update) */
  Eigen::Vector3d predictedCoMAcceleration(const Eigen::VectorXd & tau) const;

protected:
  void updateJacobian();
  void updateb();

  const mc_rbdyn::Robot & robot_;
  mc_tvm::CoM & com_;
  std::vector<const mc_rbdyn::RobotFrame *> contactFrames_;
  std::vector<bool> activeContacts_;
  tvm::VariablePtr slack_;
  int maxEdges_;
  int nEdges_ = 0;
  Eigen::MatrixX2d normals_;
  Eigen::VectorXd offsets_;
  double omega_ = 3.0;
  double gamma_ = 5.0;

  // c_ddot = A tau + a (horizontal rows used), computed in updateJacobian
  Eigen::MatrixXd A_;
  Eigen::Vector3d a_ = Eigen::Vector3d::Zero();
  // Normal contact forces fz = Fz tau + fz0 (+ offsets), computed in updateJacobian
  Eigen::MatrixXd Fz_;
  Eigen::VectorXd fz0_;
  Eigen::VectorXd normalForceOffsets_;
  const Eigen::VectorXd * referenceTorque_ = nullptr;
};

using TorqueDCMBarrierFunctionPtr = std::shared_ptr<TorqueDCMBarrierFunction>;

} // namespace mc_tvm
