/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_tasks/CartesianImpedanceTask.h>

#include <mc_tasks/MetaTaskLoader.h>

#include <mc_tvm/Robot.h>

#include <mc_rtc/gui/ArrayInput.h>
#include <mc_rtc/gui/ArrayLabel.h>
#include <mc_rtc/gui/Checkbox.h>
#include <mc_rtc/gui/NumberInput.h>
#include <mc_rtc/gui/Transform.h>

namespace mc_tasks
{

CartesianImpedanceTask::CartesianImpedanceTask(const mc_rbdyn::RobotFrame & frame, double stiffness, double weight)
: StaticWrenchTask(frame, weight), posTarget_(sva::PTransformd::Identity()), velTarget_(sva::MotionVecd::Zero()),
  wrenchFeedforward_(sva::ForceVecd::Zero()), posError_(sva::MotionVecd::Zero()),
  velError_(sva::MotionVecd::Zero()), impedanceWrench_(sva::ForceVecd::Zero()),
  gravityWrench_(sva::ForceVecd::Zero()), externalWrench_(sva::ForceVecd::Zero()), comJac_(frame.robot().mb()),
  mass_(0.0), gravityTorque_(Eigen::VectorXd::Zero(frame.robot().mb().nrDof()))
{
  type_ = "cartesian_impedance";
  name_ = "cartesian_impedance_" + frame.robot().name() + "_" + frame.name();
  for(const auto & b : frame.robot().mb().bodies()) { mass_ += b.inertia().mass(); }
  setStiffness(stiffness);
  setDamping(2.0 * std::sqrt(stiffness));
  reset();
}

CartesianImpedanceTask::CartesianImpedanceTask(const mc_rbdyn::RobotFrame & frame,
                                               const mc_rbdyn::Frame & relative,
                                               double stiffness,
                                               double weight)
: CartesianImpedanceTask(frame, stiffness, weight)
{
  relative_ = &relative;
  name_ = "cartesian_impedance_" + frame.robot().name() + "_" + frame.name() + "_in_" + relative.name();
  reset();
}

void CartesianImpedanceTask::reset()
{
  StaticWrenchTask::reset();
  posTarget_ = relative_ ? frame().position() * relative_->position().inv() : frame().position();
  velTarget_ = sva::MotionVecd::Zero();
  wrenchFeedforward_ = sva::ForceVecd::Zero();
}

void CartesianImpedanceTask::setRelativeFrame(const mc_rbdyn::Frame & relative)
{
  const auto X_0_t = worldPosTarget();
  relative_ = &relative;
  posTarget_ = X_0_t * relative_->position().inv(); // X_r_t = X_0_t X_r_0
  velTarget_ = sva::MotionVecd::Zero();
}

void CartesianImpedanceTask::clearRelativeFrame()
{
  posTarget_ = worldPosTarget();
  relative_ = nullptr;
  velTarget_ = sva::MotionVecd::Zero();
}

sva::PTransformd CartesianImpedanceTask::worldPosTarget() const
{
  return relative_ ? posTarget_ * relative_->position() : posTarget_; // X_0_t = X_r_t X_0_r
}

sva::MotionVecd CartesianImpedanceTask::worldVelTarget() const
{
  if(!relative_) { return velTarget_; }
  // Target attached to the moving relative frame r, with a relative velocity v_rel expressed in r:
  //   omega_t = omega_r + R_r omega_rel
  //   v_t     = v_r + omega_r x (p_t - p_r) + R_r v_rel
  const auto & X_0_r = relative_->position();
  const sva::MotionVecd V_r = relative_->velocity(); // world orientation, at the origin of r
  const Eigen::Matrix3d R_r = X_0_r.rotation().transpose(); // r coordinates -> world coordinates
  const Eigen::Vector3d p_rt = worldPosTarget().translation() - X_0_r.translation();
  return sva::MotionVecd(V_r.angular() + R_r * velTarget_.angular(),
                         V_r.linear() + V_r.angular().cross(p_rt) + R_r * velTarget_.linear());
}

void CartesianImpedanceTask::computeGravityTorque()
{
  // g(q) = dU/dq with U = m g0^T c(q): g(q) = m J_com^T g0, g0 = mbc.gravity (upward, as used by RBDyn)
  const auto & robot = frame().robot();
  const Eigen::MatrixXd & Jcom = comJac_.jacobian(robot.mb(), robot.mbc());
  gravityTorque_ = mass_ * Jcom.transpose() * robot.mbc().gravity;
}

void CartesianImpedanceTask::update(mc_solver::QPSolver &)
{
  const auto & robot = frame().robot();

  // Errors in world orientation at the frame origin: x_d - x and xd_dot - x_dot
  posError_ = sva::transformError(frame().position(), worldPosTarget());
  velError_ = worldVelTarget() - frame().velocity();

  // K e + D e_dot + F_ff
  impedanceWrench_ = sva::ForceVecd(Eigen::Vector6d(stiffness_.cwiseProduct(posError_.vector())
                                                    + damping_.cwiseProduct(velError_.vector())))
                     + wrenchFeedforward_;

  // Joint-space terms mapped through J^{+T} (zero on the floating-base columns)
  const Eigen::MatrixXd JpinvT = staticJacobianTranspose();

  computeGravityTorque();
  gravityWrench_ = sva::ForceVecd(Eigen::Vector6d(JpinvT * gravityTorque_));

  // Dynamics convention: M qddot + C = tau + tau_ext, so compensating tau_ext means commanding -tau_ext
  externalWrench_ = sva::ForceVecd(Eigen::Vector6d(JpinvT * robot.tvmRobot().tauExternal()));

  sva::ForceVecd target = impedanceWrench_;
  if(compensateGravity_) { target += gravityWrench_; }
  if(compensateExternalForces_) { target -= externalWrench_; }
  targetWrench(target);
}

void CartesianImpedanceTask::load(mc_solver::QPSolver & solver, const mc_rtc::Configuration & config)
{
  // Not TrajectoryTaskGeneric::load: its "stiffness"/"damping" keys set the task-dynamics gains
  MetaTask::load(solver, config);
  if(config.has("weight")) { weight(config("weight")); }
  if(config.has("pinvDamping")) { pinvDamping(config("pinvDamping")); }
  auto loadGains = [&](const std::string & key, void (CartesianImpedanceTask::*setVec)(const Eigen::Vector6d &),
                       void (CartesianImpedanceTask::*setScalar)(double))
  {
    if(!config.has(key)) { return; }
    if(config(key).size()) { (this->*setVec)(config(key)); }
    else { (this->*setScalar)(config(key)); }
  };
  loadGains("stiffness", &CartesianImpedanceTask::setStiffness, &CartesianImpedanceTask::setStiffness);
  if(config.has("stiffness") && !config.has("damping"))
  {
    setDamping(Eigen::Vector6d(2.0 * stiffness_.cwiseSqrt()));
  }
  loadGains("damping", &CartesianImpedanceTask::setDamping, &CartesianImpedanceTask::setDamping);
  if(config.has("compensateGravity")) { setCompensateGravity(config("compensateGravity")); }
  if(config.has("compensateExternalForces")) { setCompensateExternalForces(config("compensateExternalForces")); }
  if(config.has("target")) { setPosTarget(config("target")); }
  if(config.has("wrenchFeedforward")) { setWrenchFeedforward(config("wrenchFeedforward")); }
}

void CartesianImpedanceTask::addToGUI(mc_rtc::gui::StateBuilder & gui)
{
  StaticWrenchTask::addToGUI(gui);
  const std::vector<std::string> gainNames = {"Rx", "Ry", "Rz", "Tx", "Ty", "Tz"};

  gui.addElement({"Tasks", name_, "Gains"}, mc_rtc::gui::ArrayInput("Stiffness", gainNames, stiffness_),
                 mc_rtc::gui::ArrayInput("Damping", gainNames, damping_),
                 mc_rtc::gui::NumberInput(
                     "Constant stiffness (damping 2 sqrt(K))", [this]() { return stiffness_[3]; },
                     [this](const double & k)
                     {
                       setStiffness(k);
                       setDamping(2.0 * std::sqrt(k));
                     }));

  gui.addElement({"Tasks", name_, "Compensation"},
                 mc_rtc::gui::Checkbox(
                     "Compensate gravity", [this]() { return isCompensatingGravity(); },
                     [this]() { setCompensateGravity(!isCompensatingGravity()); }),
                 mc_rtc::gui::Checkbox(
                     "Compensate external forces", [this]() { return isCompensatingExternalForces(); },
                     [this]() { setCompensateExternalForces(!isCompensatingExternalForces()); }),
                 mc_rtc::gui::ArrayLabel("Gravity wrench", [this]() { return gravityWrench_; }),
                 mc_rtc::gui::ArrayLabel("External wrench", [this]() { return externalWrench_; }));

  gui.addElement({"Tasks", name_, "Target"},
                 mc_rtc::gui::Transform(
                     "pos_target", [this]() { return worldPosTarget(); },
                     [this](const sva::PTransformd & X_0_t)
                     { posTarget_ = relative_ ? X_0_t * relative_->position().inv() : X_0_t; }),
                 mc_rtc::gui::Transform("pos", [this]() { return frame().position(); }),
                 mc_rtc::gui::ArrayInput(
                     "vel_target", [this]() { return velTarget_; },
                     [this](const sva::MotionVecd & v) { velTarget_ = v; }));

  gui.addElement({"Tasks", name_, "Details"}, mc_rtc::gui::ArrayLabel("Position error", [this]() { return posError_; }),
                 mc_rtc::gui::ArrayLabel("Velocity error", [this]() { return velError_; }),
                 mc_rtc::gui::ArrayLabel("Impedance wrench", [this]() { return impedanceWrench_; }));
}

void CartesianImpedanceTask::addToLogger(mc_rtc::Logger & logger)
{
  StaticWrenchTask::addToLogger(logger);
  logger.addLogEntry(name_ + "_stiffness", this, [this]() { return stiffness_; });
  logger.addLogEntry(name_ + "_damping", this, [this]() { return damping_; });
  logger.addLogEntry(name_ + "_posTarget_world", this, [this]() { return worldPosTarget(); });
  logger.addLogEntry(name_ + "_velTarget_world", this, [this]() { return worldVelTarget(); });
  logger.addLogEntry(name_ + "_posError", this, [this]() { return posError_; });
  logger.addLogEntry(name_ + "_velError", this, [this]() { return velError_; });
  logger.addLogEntry(name_ + "_impedanceWrench", this, [this]() { return impedanceWrench_; });
  logger.addLogEntry(name_ + "_gravityWrench", this, [this]() { return gravityWrench_; });
  logger.addLogEntry(name_ + "_externalWrench", this, [this]() { return externalWrench_; });
  logger.addLogEntry(name_ + "_compensateGravity", this, [this]() { return compensateGravity_; });
  logger.addLogEntry(name_ + "_compensateExternalForces", this, [this]() { return compensateExternalForces_; });
}

} // namespace mc_tasks

namespace
{

static auto registered = mc_tasks::MetaTaskLoader::register_load_function(
    "cartesian_impedance",
    [](mc_solver::QPSolver & solver, const mc_rtc::Configuration & config)
    {
      const auto robotIndex = robotIndexFromConfig(config, solver.robots(), "cartesian_impedance");
      const auto & robot = solver.robots().robot(robotIndex);
      const auto & frame = robot.frame(config("frame"));
      std::shared_ptr<mc_tasks::CartesianImpedanceTask> t;
      if(config.has("relative"))
      {
        t = std::make_shared<mc_tasks::CartesianImpedanceTask>(frame, robot.frame(config("relative")));
      }
      else { t = std::make_shared<mc_tasks::CartesianImpedanceTask>(frame); }
      t->reset();
      t->load(solver, config);
      return t;
    });

} // namespace
