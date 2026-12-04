/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tasks/WrenchTask.h>
#include <SpaceVecAlg/EigenTypedef.h>
#include <SpaceVecAlg/ForceVec.h>
#include <SpaceVecAlg/MotionVec.h>
#include <SpaceVecAlg/SpaceVecAlg>
#include <Eigen/src/Core/Matrix.h>

namespace mc_tasks
{
/*! \brief Operational space control of a frame (Khatib 1987), in torque control.
 *
 * The task computes the operational space wrench (Handbook of Robotics, Eqs. 7.15 and 26.3)
 *
 *   \f[
 *     F = \Lambda(q)\,[\ddot{x}_{ff} + K_p (x_d - x) + K_d (\dot{x}_d - \dot{x})] + \mu(q,\dot{q}) + p(q)
 *         + F_i + \bar{J}^T (\tau_{ff} - \tau_{ext})
 *   \f]
 *
 * and passes it to the WrenchTask, which enforces \f$\bar{J}^T \tau = F\f$ with the dynamically consistent inverse
 * \f$\bar{J}^T = \Lambda J M^{-1}\f$. Without contact, the closed loop is
 * \f$\ddot{e} + K_d \dot{e} + K_p e = 0\f$ (unit-mass decoupled dynamics); with an external wrench \f$h_e\f$ it is an
 * impedance of inertia \f$\Lambda\f$, damping \f$\Lambda K_d\f$ and stiffness \f$\Lambda K_p\f$.
 *
 * - \f$\mu + p = \bar{J}^T C - \Lambda \dot{J}\dot{q}\f$ (C includes gravity) is added when gravity compensation is
 *   enabled,
 * - \f$F_i = \mathrm{sat}(K_i \int (x_d - x)\,dt)\f$ is an optional integral wrench with anti-windup,
 * - \f$\tau_{ff}\f$ (actuated joints) and \f$\tau_{ext}\f$ (estimated external torques, with the dynamics convention
 *   \f$M\ddot{q} + C = \tau + \tau_{ext}\f$) are optional joint torques mapped through \f$\bar{J}^T\f$.
 *
 * Near a kinematic singularity \f$\Lambda\f$ goes to infinity in the singular directions, and so do the target wrench
 * and the effective weight of the task there. WrenchTask::pinvDamping() caps \f$\Lambda\f$ with a damped inversion,
 * \f$\Lambda = (J M^{-1} J^T + \lambda^2 I)^{-1}\f$, which is then the \f$\Lambda\f$ used above and in \f$\bar{J}^T\f$.
 *
 * Gains are vectors ordered as sva motion vectors: [Rx, Ry, Rz, Tx, Ty, Tz], in 1/s^2 (Kp) and 1/s (Kd).
 * By default \f$x_d = x\f$, \f$\dot{x}_d = 0\f$, \f$K_i = 0\f$ and all additional terms are zero.
 * Errors, velocities and wrenches are expressed in the world orientation at the frame origin.
 */
struct MC_TASKS_DLLAPI OperationalSpaceTask : public WrenchTask
{
public:
  /*! \brief Constructor
   *
   * \param solver QP solver instance
   *
   * \param frame Frame controlled by this task
   *
   * \param stiffness Task stiffness Kp (1/s^2), damping is set to 2 sqrt(Kp)
   *
   * \param weight Task weight
   */
  OperationalSpaceTask(const mc_solver::QPSolver & solver,
                       const mc_rbdyn::RobotFrame & frame,
                       double stiffness = 100.0,
                       double weight = 500.0);

  /*! \brief Constructor
   *
   * \param solver QP solver instance
   *
   * \param bodyName Name of the body to control
   *
   * \param rIndex Index of the robot controlled by this task
   *
   * \param stiffness Task stiffness
   *
   * \param weight Task weight
   */
  OperationalSpaceTask(const mc_solver::QPSolver & solver,
                       const std::string & bodyName,
                       unsigned int rIndex,
                       double stiffness = 100.0,
                       double weight = 500.0);

  void reset() override;

  void setStiffness(double stiffness) { setStiffness(Eigen::Vector6d::Constant(stiffness)); }
  void setDamping(double damping) { setDamping(Eigen::Vector6d::Constant(damping)); }
  void setStiffness(const Eigen::Vector6d & stiffness) { stiffness_ = stiffness; }
  void setDamping(const Eigen::Vector6d & damping) { damping_ = damping; }
  void enableIntegralTerm(bool enable);
  // Set the integral gain, activating the integral term if is not already enabled
  void setIntegralGain(double integralGain) { setIntegralGain(Eigen::Vector6d::Constant(integralGain)); }
  void setMaxIntegralWrench(double maxIntegralForce, double maxIntegralTorque)
  {
    // sva::ForceVecd(couple, force)
    setMaxIntegralWrench(
        sva::ForceVecd(Eigen::Vector3d::Constant(maxIntegralTorque), Eigen::Vector3d::Constant(maxIntegralForce)));
  }
  void setIntegralGain(const Eigen::Vector6d & integralGain)
  {
    integralGain_ = integralGain;
    enableIntegralTerm(true);
  }
  void setMaxIntegralWrench(const sva::ForceVecd & maxIntegralWrench) { maxIntegralWrench_ = maxIntegralWrench; }
  void setMaxIntegralForce(double maxIntegralForce)
  { setMaxIntegralWrench(sva::ForceVecd(maxIntegralWrench_.couple(), Eigen::Vector3d::Constant(maxIntegralForce))); }
  void setMaxIntegralTorque(double maxIntegralTorque)
  { setMaxIntegralWrench(sva::ForceVecd(Eigen::Vector3d::Constant(maxIntegralTorque), maxIntegralWrench_.force())); }

  void setPosTarget(const sva::PTransformd & xd) { posTarget_ = xd; }
  void setVelTarget(const sva::MotionVecd & xd_dot) { velTarget_ = xd_dot; }
  void setAccelerationFeedforward(const sva::MotionVecd & xd_ddot) { accelerationFeedforward_ = xd_ddot; }
  /*! \brief Feedforward torque on the actuated joints (size nrDof, or nrDof - 6 for a floating base) */
  void setTorqueFeedforward(const Eigen::VectorXd & tau_ff);
  void setDeriveVelocityTargetFromPosition(bool compute);

  const Eigen::Vector6d & stiffness() const { return stiffness_; }
  const Eigen::Vector6d & damping() const { return damping_; }
  const sva::PTransformd & posTarget() const { return posTarget_; }
  const sva::MotionVecd & velTarget() const { return velTarget_; }
  const sva::MotionVecd & accelerationFeedforward() const { return accelerationFeedforward_; }
  const Eigen::VectorXd & torqueFeedforward() const { return torqueFeedforward_; }
  const Eigen::Vector6d & integralGain() const { return integralGain_; }
  const sva::ForceVecd & maxIntegralWrench() const { return maxIntegralWrench_; }
  bool integralTermEnabled() const { return integralTermEnabled_; }
  bool deriveVelocityTargetFromPosition() const { return deriveVelocityTargetFromPosition_; }

  /*! \brief Estimated external torques on the actuated joints */
  Eigen::VectorXd torqueExternalForces() const { return torqueExtForcesCompensation_.tail(nbActuatedJoints); }
  const sva::ForceVecd & gravityWrench() const { return wrenchGravityCompensation_; }
  void setCompensateExternalForces(bool compensate) { compensateExternalForces_ = compensate; }
  bool isCompensatingExternalForces() const { return compensateExternalForces_; }
  void setCompensateGravity(bool compensate) { compensateGravity_ = compensate; }
  bool isCompensatingGravity() const { return compensateGravity_; }

  bool useAutoDamping() const { return useAutoDamping_; }
  void setUseAutoDamping(bool use);
  Eigen::Vector6d autoDampingNaturalFrequency() const { return omega_n_; }
  void setAutoDampingNaturalFrequency(const Eigen::Vector6d & omega_n);
  Eigen::Vector6d autoDampingDampingRatio() const { return zeta_; }
  void setAutoDampingDampingRatio(const Eigen::Vector6d & zeta);

protected:
  void addToGUI(mc_rtc::gui::StateBuilder & gui) override;
  void addToLogger(mc_rtc::Logger & logger) override;
  void update(mc_solver::QPSolver & solver) override;
  sva::PTransformd posTarget_; // xd
  sva::MotionVecd velTarget_; // xd_dot

private:
  /** Robot handled by the task */
  const mc_rbdyn::Robots & robots_;
  unsigned int rIndex_;

  const int nbFloatingBaseDofs; // 6 for a floating base, 0 otherwise
  const int nbActuatedJoints; // Number of actuated dofs (excluding floating base)

  Eigen::Vector6d stiffness_; // Kp
  Eigen::Vector6d damping_; // Kd
  bool integralTermEnabled_ = false;
  Eigen::Vector6d integralGain_; // Ki
  sva::ForceVecd maxIntegralWrench_; // Anti-windup limits for the integral term
  sva::ForceVecd integralWrench_; // K_i * integralError_

  sva::MotionVecd accelerationFeedforward_; // xd_ddot
  Eigen::VectorXd torqueFeedforward_; // tau_ff, actuated joints only
  /** True if the task is compensating external forces */
  bool compensateExternalForces_ = false;
  Eigen::VectorXd torqueExtForcesCompensation_; // tau_ext, full dof vector
  /** True if the task is compensating gravity */
  bool compensateGravity_ = false;
  sva::ForceVecd wrenchGravityCompensation_; // mu + p (Cartesian Coriolis + gravity compensation)
  void computeForceGravityCompensation();

  sva::MotionVecd posError_;
  sva::MotionVecd velError_;
  sva::MotionVecd integralError_;

  sva::ForceVecd wrenchTarget_;

  bool deriveVelocityTargetFromPosition_ = false;
  sva::PTransformd prevPosTarget_;

  bool useAutoDamping_ = false;
  Eigen::Vector6d omega_n_; // Natural frequency for critical damping (used if useAutoDamping_ is true)
  Eigen::Vector6d zeta_; // Damping ratio (used if useAutoDamping_ is true)
};

} // namespace mc_tasks
