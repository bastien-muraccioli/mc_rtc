/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_tasks/StaticWrenchTask.h>

#include <mc_tasks/MetaTaskLoader.h>

#include <mc_tvm/StaticWrenchFunction.h>

#include <mc_rtc/gui/ArrayLabel.h>
#include <mc_rtc/gui/Checkbox.h>
#include <mc_rtc/gui/Force.h>
#include <mc_rtc/gui/NumberInput.h>

namespace mc_tasks
{

static inline mc_rtc::void_ptr_caster<mc_tvm::StaticWrenchFunction> tvm_error{};

StaticWrenchTask::StaticWrenchTask(const mc_rbdyn::RobotFrame & frame, double weight, double pinvDamping)
: TrajectoryTaskGeneric(frame.robot().robots(), frame.robot().robotIndex(), 0, weight), frame_(frame)
{
  if(backend_ != Backend::TVM)
  {
    mc_rtc::log::error_and_throw("[StaticWrenchTask] Only implemented for the TVM backend, got {}", backend_);
  }
  finalize<Backend::TVM, mc_tvm::StaticWrenchFunction>(frame, pinvDamping);
  type_ = "static_wrench";
  name_ = "static_wrench_" + frame.robot().name() + "_" + frame.name();
  isNoneTaskDynamics_ = true;
}

void StaticWrenchTask::reset()
{
  TrajectoryTaskGeneric::reset();
  tvm_error(errorT)->reset();
}

void StaticWrenchTask::load(mc_solver::QPSolver & solver, const mc_rtc::Configuration & config)
{
  TrajectoryTaskGeneric::load(solver, config);
  if(config.has("pinvDamping")) { pinvDamping(config("pinvDamping")); }
  loadCompensation(config);
  if(config.has("target")) { targetWrench(config("target")); }
}

void StaticWrenchTask::targetTorque(const Eigen::VectorXd & tau)
{ tvm_error(errorT)->targetTorque(tau); }

sva::ForceVecd StaticWrenchTask::targetWrench() const
{ return tvm_error(errorT)->targetWrench(); }

void StaticWrenchTask::targetWrench(const sva::ForceVecd & worldWrench)
{ tvm_error(errorT)->targetWrench(worldWrench); }

sva::ForceVecd StaticWrenchTask::currentWrench()
{ return tvm_error(errorT)->currentWrench(); }

double StaticWrenchTask::pinvDamping() const
{ return tvm_error(errorT)->damping(); }

void StaticWrenchTask::pinvDamping(double lambda)
{ tvm_error(errorT)->damping(lambda); }

Eigen::MatrixXd StaticWrenchTask::staticJacobianTranspose() const
{ return tvm_error(errorT)->staticJacobianTranspose(); }

void StaticWrenchTask::setCompensateGravity(bool compensate)
{ tvm_error(errorT)->setCompensateGravity(compensate); }

bool StaticWrenchTask::isCompensatingGravity() const
{ return tvm_error(errorT)->isCompensatingGravity(); }

void StaticWrenchTask::setCompensateExternalForces(bool compensate)
{ tvm_error(errorT)->setCompensateExternalForces(compensate); }

bool StaticWrenchTask::isCompensatingExternalForces() const
{ return tvm_error(errorT)->isCompensatingExternalForces(); }

sva::ForceVecd StaticWrenchTask::gravityWrench() const
{ return tvm_error(errorT)->gravityWrench(); }

sva::ForceVecd StaticWrenchTask::externalWrench() const
{ return tvm_error(errorT)->externalWrench(); }

sva::ForceVecd StaticWrenchTask::commandedWrench() const
{ return tvm_error(errorT)->commandedWrench(); }

void StaticWrenchTask::loadCompensation(const mc_rtc::Configuration & config)
{
  if(config.has("compensateGravity")) { setCompensateGravity(config("compensateGravity")); }
  if(config.has("compensateExternalForces")) { setCompensateExternalForces(config("compensateExternalForces")); }
}

void StaticWrenchTask::addToLogger(mc_rtc::Logger & logger)
{
  logger.addLogEntry(name_ + "_wrench_current", this, [this]() { return currentWrench(); });
  logger.addLogEntry(name_ + "_wrench_target", this, [this]() { return targetWrench(); });
  logger.addLogEntry(name_ + "_wrench_commanded", this, [this]() { return commandedWrench(); });
  logger.addLogEntry(name_ + "_gravityWrench", this, [this]() { return gravityWrench(); });
  logger.addLogEntry(name_ + "_externalWrench", this, [this]() { return externalWrench(); });
  logger.addLogEntry(name_ + "_compensateGravity", this, [this]() { return isCompensatingGravity(); });
  logger.addLogEntry(name_ + "_compensateExternalForces", this, [this]() { return isCompensatingExternalForces(); });
  logger.addLogEntry(name_ + "_eval", this, [this]() { return eval(); });
  logger.addLogEntry(name_ + "_weight", this, [this]() { return weight(); });
  logger.addLogEntry(name_ + "_dimWeight", this, [this]() { return dimWeight(); });
}

void StaticWrenchTask::addToGUI(mc_rtc::gui::StateBuilder & gui)
{
  MetaTask::addToGUI(gui);
  auto fConf_target = mc_rtc::gui::ForceConfig();
  fConf_target.color = mc_rtc::gui::Color::Blue;
  fConf_target.force_scale = 0.01;
  auto fConf_current = mc_rtc::gui::ForceConfig();
  fConf_current.color = mc_rtc::gui::Color::Yellow;
  fConf_current.force_scale = 0.01;
  gui.addElement({"Tasks", name_, "Wrench"},
                 mc_rtc::gui::Force(
                     "wrench_target", fConf_target, [this]() { return this->commandedWrench(); },
                     [this]() { return this->frame_->position(); }),
                 mc_rtc::gui::Force(
                     "wrench", fConf_current, [this]() { return this->currentWrench(); },
                     [this]() { return this->frame_->position(); }));
  gui.addElement(
      {"Tasks", name_, "Gains"},
      mc_rtc::gui::NumberInput(
          "weight", [this]() { return this->weight(); }, [this](const double & w) { this->weight(w); }),
      mc_rtc::gui::NumberInput(
          "pinvDamping", [this]() { return this->pinvDamping(); }, [this](const double & d) { this->pinvDamping(d); }));
  gui.addElement({"Tasks", name_, "Compensation"},
                 mc_rtc::gui::Checkbox(
                     "Compensate gravity", [this]() { return isCompensatingGravity(); },
                     [this]() { setCompensateGravity(!isCompensatingGravity()); }),
                 mc_rtc::gui::Checkbox(
                     "Compensate external forces", [this]() { return isCompensatingExternalForces(); },
                     [this]() { setCompensateExternalForces(!isCompensatingExternalForces()); }),
                 mc_rtc::gui::ArrayLabel("Gravity wrench", [this]() { return gravityWrench(); }),
                 mc_rtc::gui::ArrayLabel("External wrench", [this]() { return externalWrench(); }));
}

} // namespace mc_tasks

namespace
{

static auto registered = mc_tasks::MetaTaskLoader::register_load_function(
    "static_wrench",
    [](mc_solver::QPSolver & solver, const mc_rtc::Configuration & config)
    {
      const auto robotIndex = robotIndexFromConfig(config, solver.robots(), "static_wrench");
      const auto & frame = solver.robots().robot(robotIndex).frame(config("frame"));
      auto t =
          std::make_shared<mc_tasks::StaticWrenchTask>(frame, config("weight", 500.0), config("pinvDamping", 1e-2));
      t->reset();
      t->load(solver, config);
      return t;
    });

} // namespace
