/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tasks/TrajectoryTaskGeneric.h>

#include <mc_rbdyn/RobotFrame.h>
#include <SpaceVecAlg/SpaceVecAlg>

namespace mc_tasks
{

/*! \brief Control a frame 6D wrench */
struct MC_TASKS_DLLAPI WrenchTask : public TrajectoryTaskGeneric
{
public:
  /*! \brief Constructor
   *
   * \param frame Frame controlled by this task
   *
   * \param weight Task weight
   */
  WrenchTask(const mc_rbdyn::RobotFrame & frame, double weight = 500.0);

  /*! \brief Constructor
   *
   * Prefer the frame-based constructor
   *
   * \param surfaceName Name of the surface frame to control
   *
   * \param robots Robots controlled by this task
   *
   * \param robotIndex Index of the robot controlled by this task
   *
   * \param weight Task weight
   *
   */
  WrenchTask(const std::string & surfaceName,
             const mc_rbdyn::Robots & robots,
             unsigned int robotIndex,
             double weight = 500);

  /*! \brief Reset the task
   *
   * Set the task target to the current frame position
   *
   * Reset its target velocity and acceleration to zero.
   *
   */
  void reset() override;

  /*! \brief Get the task's target */
  sva::ForceVecd targetWrench() const;

  /*! \brief Set the task's target
   *
   * \param wrench Target in world frame
   *
   */
  void targetWrench(const sva::ForceVecd & worldWrench);

  /*! \brief Set the task's target as a joint torque
   *
   * The target wrench is \f$\bar{J}^T \tau\f$, recomputed at every solver update with the Jacobian used by the
   * task (no one-step delay as when computing it from dynamicJacobianTranspose() before the solve). Setting a
   * wrench target or resetting the task goes back to a wrench target.
   *
   * \param tau Full dof vector in RBDyn order (floating-base entries used as given, usually zero)
   */
  void targetTorque(const Eigen::VectorXd & tau);

  /*! \brief Retrieve the controlled frame name */
  inline const std::string & frameName() const noexcept { return frame_->name(); }

  /*! \brief Return the controlled frame (const) */
  const mc_rbdyn::RobotFrame & frame() const noexcept { return *frame_; }

  /** Returns the wrench of the frame in the inertial frame */
  sva::ForceVecd currentWrench();

  ///** Returns the Transpose of the Jacobian mapping joint torques to the frame wrench */
  Eigen::MatrixXd dynamicJacobianTranspose() const noexcept;

  Eigen::Matrix6d cartesianInertia() const noexcept;

  void load(mc_solver::QPSolver & solver, const mc_rtc::Configuration & config) override;

  /*! \brief Damping lambda of the operational space inertia inversion, \f$\Lambda = (J M^{-1} J^T + \lambda^2
   * I)^{-1}\f$ (0, the default, gives the exact \f$\Lambda\f$). Not the task-dynamics damping. */
  double pinvDamping() const;
  void pinvDamping(double lambda);

  /*! \brief Compensate gravity in the commanded wrench (\f$\mu + p = \bar{J}^T C - \Lambda \dot{J}\dot{q}\f$, gravity +
   * Coriolis/centrifugal), off by default. The operational space counterpart of TorqueTask::setCompensateGravity. */
  void setCompensateGravity(bool compensate);
  bool isCompensatingGravity() const;

  /*! \brief Compensate the estimated external torques in the commanded wrench (\f$\bar{J}^T \tau_{ext}\f$), off by
   * default. The operational space counterpart of TorqueTask::setCompensateExternalForces (convention M qddot + C = tau
   * + tau_ext). */
  void setCompensateExternalForces(bool compensate);
  bool isCompensatingExternalForces() const;

  /*! \brief \f$\mu + p = \bar{J}^T C - \Lambda \dot{J}\dot{q}\f$, gravity + Coriolis/centrifugal, computed at every
   * solver update whether or not it is compensated */
  sva::ForceVecd gravityWrench() const;

  /*! \brief \f$\bar{J}^T \tau_{ext}\f$, computed at every solver update whether or not it is compensated */
  sva::ForceVecd externalWrench() const;

  /*! \brief Wrench enforced by the task: target plus the enabled compensation terms */
  sva::ForceVecd commandedWrench() const;

protected:
  mc_rbdyn::ConstRobotFramePtr frame_;
  /*! \brief Read compensateGravity / compensateExternalForces (for derived tasks with their own load) */
  void loadCompensation(const mc_rtc::Configuration & config);
  void addToGUI(mc_rtc::gui::StateBuilder & gui) override;
  void addToLogger(mc_rtc::Logger & logger) override;
};

} // namespace mc_tasks
