/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tasks/StaticWrenchTask.h>

#include <RBDyn/CoM.h>

namespace mc_tasks
{

/*! \brief Cartesian impedance of a frame without inertia shaping (torque control, TVM backend only).
 *
 * This is the operational space PD + gravity compensation law (Handbook of Robotics, Sec. 7.2.1, Eq. 7.3; Hogan
 * 1985):
 *
 *   \f[
 *     \tau = J^T [K (x_d - x) + D (\dot{x}_d - \dot{x}) + F_{ff}] + g(q) - \tau_{ext}
 *   \f]
 *
 * The task passes \f$F = K e + D \dot{e} + F_{ff} + J^{+T} g(q) - J^{+T} \tau_{ext}\f$ to the StaticWrenchTask, which
 * enforces \f$J^{+T}\tau = F\f$. Only the 6 task-space components of the torque are set: the null-space torque,
 * including the null-space part of \f$g(q)\f$, is left to the other tasks (e.g. a TorqueJointTask posture with
 * gravity compensation and a lower weight).
 *
 * - The end effector keeps the robot's own inertia \f$\Lambda(q)\f$ (no inertia shaping), so no force sensor is
 *   needed.
 * - With \f$K, D\f$ symmetric positive definite and \f$\dot{x}_d = 0\f$, the closed loop is passive with storage
 *   \f$V = \frac{1}{2}v^T\Lambda v + \frac{1}{2}e^T K e\f$ (Handbook Eq. 7.4). Only gravity is compensated (not
 *   Coriolis), as this argument requires.
 * - \f$\tau_{ext}\f$ follows the dynamics convention \f$M\ddot{q} + C = \tau + \tau_{ext}\f$; its compensation is off by
 *   default, since it removes the compliance to the estimated contacts.
 *
 * Gains are physical: K in N/m and Nm/rad, D in Ns/m and Nms/rad, ordered as sva vectors [Rx, Ry, Rz, Tx, Ty, Tz].
 * Errors and wrenches are expressed in world orientation at the frame origin.
 *
 * Relative mode: when a relative frame is set, the position and velocity targets are expressed in that frame and
 * the target moves with it. The relative frame receives no reaction torque from this task.
 */
struct MC_TASKS_DLLAPI CartesianImpedanceTask : public StaticWrenchTask
{
public:
  /*! \brief Constructor
   *
   * \param frame Frame controlled by this task
   *
   * \param stiffness Stiffness K (N/m and Nm/rad), damping is set to 2 sqrt(K)
   *
   * \param weight Task weight
   */
  CartesianImpedanceTask(const mc_rbdyn::RobotFrame & frame, double stiffness = 100.0, double weight = 500.0);

  /*! \brief Constructor with a relative frame
   *
   * \param frame Frame controlled by this task
   *
   * \param relative Frame in which the targets are expressed
   *
   * \param stiffness Stiffness K (N/m and Nm/rad), damping is set to 2 sqrt(K)
   *
   * \param weight Task weight
   */
  CartesianImpedanceTask(const mc_rbdyn::RobotFrame & frame,
                         const mc_rbdyn::Frame & relative,
                         double stiffness = 100.0,
                         double weight = 500.0);

  /*! \brief Set the targets to the current pose (in the relative frame if any) and zero velocity */
  void reset() override;

  void load(mc_solver::QPSolver & solver, const mc_rtc::Configuration & config) override;

  void setStiffness(double stiffness) { setStiffness(Eigen::Vector6d::Constant(stiffness)); }
  void setDamping(double damping) { setDamping(Eigen::Vector6d::Constant(damping)); }
  void setStiffness(const Eigen::Vector6d & stiffness) { stiffness_ = stiffness; }
  void setDamping(const Eigen::Vector6d & damping) { damping_ = damping; }
  const Eigen::Vector6d & stiffnessGains() const noexcept { return stiffness_; }
  const Eigen::Vector6d & dampingGains() const noexcept { return damping_; }

  /*! \brief Express the targets in \p relative from now on (the current target is kept in world) */
  void setRelativeFrame(const mc_rbdyn::Frame & relative);
  /*! \brief Express the targets in the world frame from now on (the current target is kept in world) */
  void clearRelativeFrame();
  bool hasRelativeFrame() const noexcept { return relative_ != nullptr; }

  /*! \brief Pose target, in the relative frame if any, else in the world frame */
  void setPosTarget(const sva::PTransformd & xd) { posTarget_ = xd; }
  const sva::PTransformd & posTarget() const noexcept { return posTarget_; }
  /*! \brief Velocity target, in the relative frame if any, else in the world frame */
  void setVelTarget(const sva::MotionVecd & xd_dot) { velTarget_ = xd_dot; }
  const sva::MotionVecd & velTarget() const noexcept { return velTarget_; }
  /*! \brief Pose target in the world frame */
  sva::PTransformd worldPosTarget() const;
  /*! \brief Velocity target in world orientation at the target origin */
  sva::MotionVecd worldVelTarget() const;

  /*! \brief Feedforward wrench (world orientation at the frame origin) */
  void setWrenchFeedforward(const sva::ForceVecd & wrench) { wrenchFeedforward_ = wrench; }
  const sva::ForceVecd & wrenchFeedforward() const noexcept { return wrenchFeedforward_; }

  void setCompensateGravity(bool compensate) { compensateGravity_ = compensate; }
  bool isCompensatingGravity() const noexcept { return compensateGravity_; }
  void setCompensateExternalForces(bool compensate) { compensateExternalForces_ = compensate; }
  bool isCompensatingExternalForces() const noexcept { return compensateExternalForces_; }

  const sva::MotionVecd & posError() const noexcept { return posError_; }
  const sva::MotionVecd & velError() const noexcept { return velError_; }
  /*! \brief K e + D e_dot + F_ff */
  const sva::ForceVecd & impedanceWrench() const noexcept { return impedanceWrench_; }
  /*! \brief J^{+T} g(q) */
  const sva::ForceVecd & gravityWrench() const noexcept { return gravityWrench_; }
  /*! \brief J^{+T} tau_ext */
  const sva::ForceVecd & externalWrench() const noexcept { return externalWrench_; }

protected:
  void update(mc_solver::QPSolver & solver) override;
  void addToGUI(mc_rtc::gui::StateBuilder & gui) override;
  void addToLogger(mc_rtc::Logger & logger) override;

private:
  /** Gravity torque g(q) = m J_com^T g0 (full dof vector) */
  void computeGravityTorque();

  const mc_rbdyn::Frame * relative_ = nullptr;

  Eigen::Vector6d stiffness_;
  Eigen::Vector6d damping_;

  sva::PTransformd posTarget_;
  sva::MotionVecd velTarget_;
  sva::ForceVecd wrenchFeedforward_;

  bool compensateGravity_ = true;
  bool compensateExternalForces_ = false;

  sva::MotionVecd posError_;
  sva::MotionVecd velError_;
  sva::ForceVecd impedanceWrench_;
  sva::ForceVecd gravityWrench_;
  sva::ForceVecd externalWrench_;

  rbd::CoMJacobian comJac_;
  double mass_;
  Eigen::VectorXd gravityTorque_;
};

using CartesianImpedanceTaskPtr = std::shared_ptr<CartesianImpedanceTask>;

} // namespace mc_tasks
