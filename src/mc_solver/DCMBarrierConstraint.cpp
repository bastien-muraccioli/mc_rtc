/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_solver/DCMBarrierConstraint.h>

#include <mc_solver/TVMQPSolver.h>

#include <mc_rtc/logging.h>

#include <mc_tvm/Robot.h>

#include <tvm/Variable.h>
#include <tvm/task_dynamics/None.h>

namespace mc_solver
{

DCMBarrierConstraint::DCMBarrierConstraint(const mc_rbdyn::Robots & robots,
                                           unsigned int robotIndex,
                                           double gamma,
                                           double weight,
                                           int maxEdges)
: weight_(weight)
{
  if(backend_ != QPSolver::Backend::TVM)
  {
    mc_rtc::log::error_and_throw("[DCMBarrierConstraint] Only implemented for the TVM backend, got {}", backend_);
  }
  const auto & robot = robots.robot(robotIndex);
  if(weight_ > 0) { slack_ = tvm::Space(maxEdges).createVariable(robot.name() + "_dcm_barrier_slack"); }
  function_ = std::make_shared<mc_tvm::DCMBarrierFunction>(robot, maxEdges, slack_);
  function_->gamma(gamma);
}

DCMBarrierConstraint::DCMBarrierConstraint(const mc_rbdyn::Robots & robots,
                                           unsigned int robotIndex,
                                           const std::vector<const mc_rbdyn::RobotFrame *> & contactFrames,
                                           double gamma,
                                           double weight,
                                           int maxEdges)
: weight_(weight)
{
  if(backend_ != QPSolver::Backend::TVM)
  {
    mc_rtc::log::error_and_throw("[DCMBarrierConstraint] Only implemented for the TVM backend, got {}", backend_);
  }
  const auto & robot = robots.robot(robotIndex);
  robot_ = &robot;
  if(weight_ > 0)
  {
    // One more slack per contact frame for the unilaterality rows
    slack_ = tvm::Space(maxEdges + static_cast<int>(contactFrames.size()))
                 .createVariable(robot.name() + "_dcm_barrier_slack");
  }
  torqueFunction_ = std::make_shared<mc_tvm::TorqueDCMBarrierFunction>(robot, contactFrames, maxEdges, slack_);
  torqueFunction_->gamma(gamma);
}

tvm::function::abstract::LinearFunction & DCMBarrierConstraint::linearFunction() const
{
  if(torqueFunction_) { return *torqueFunction_; }
  return *function_;
}

void DCMBarrierConstraint::activeContacts(const std::vector<bool> & active)
{
  if(torqueFunction_) { torqueFunction_->activeContacts(active); }
}

void DCMBarrierConstraint::normalForceOffsets(const Eigen::VectorXd & fz)
{
  if(torqueFunction_) { torqueFunction_->normalForceOffsets(fz); }
}

void DCMBarrierConstraint::referenceTorque(const Eigen::VectorXd * tau)
{
  if(torqueFunction_) { torqueFunction_->referenceTorque(tau); }
}

Eigen::VectorXd DCMBarrierConstraint::predictedNormalForces() const
{
  if(!torqueFunction_) { return {}; }
  return torqueFunction_->predictedNormalForces(robot_->tvmRobot().tau()->value());
}

Eigen::Vector2d DCMBarrierConstraint::dcm() const
{ return torqueFunction_ ? torqueFunction_->dcm() : function_->dcm(); }

Eigen::Vector3d DCMBarrierConstraint::predictedCoMAcceleration() const
{
  if(!torqueFunction_ || !torqueFunction_->active()) { return Eigen::Vector3d::Zero(); }
  return torqueFunction_->predictedCoMAcceleration(robot_->tvmRobot().tau()->value());
}

double DCMBarrierConstraint::minMargin() const
{ return torqueFunction_ ? torqueFunction_->minMargin() : function_->minMargin(); }

void DCMBarrierConstraint::supportPolygon(const std::vector<Eigen::Vector2d> & vertices, double omega)
{
  if(torqueFunction_)
  {
    torqueFunction_->omega(omega);
    torqueFunction_->supportPolygon(vertices);
  }
  else
  {
    function_->omega(omega);
    function_->supportPolygon(vertices);
  }
}

void DCMBarrierConstraint::disable()
{
  if(torqueFunction_) { torqueFunction_->disable(); }
  else
  {
    function_->disable();
  }
}

void DCMBarrierConstraint::weight(double w)
{
  if(!soft())
  {
    mc_rtc::log::warning("[DCMBarrierConstraint] The barrier is hard, the weight is ignored");
    return;
  }
  if(w <= 0)
  {
    mc_rtc::log::warning("[DCMBarrierConstraint] The weight of a soft barrier must be > 0, got {}", w);
    return;
  }
  weight_ = w;
  if(slackTask_) { slackTask_->requirements.weight() = w; }
}

Eigen::VectorXd DCMBarrierConstraint::slack() const
{
  if(!slack_) { return Eigen::VectorXd::Zero(linearFunction().size()); }
  return slack_->value();
}

void DCMBarrierConstraint::addToSolverImpl(QPSolver & solver)
{
  auto & problem = tvm_solver(solver).problem();
  if(torqueFunction_)
  {
    barrier_ = problem.add(torqueFunction_ >= 0., tvm::task_dynamics::None(), {tvm::requirements::PriorityLevel(0)});
  }
  else
  {
    barrier_ = problem.add(function_ >= 0., tvm::task_dynamics::None(), {tvm::requirements::PriorityLevel(0)});
  }
  if(slack_)
  {
    slackBound_ = problem.add(slack_ >= 0., tvm::task_dynamics::None(), {tvm::requirements::PriorityLevel(0)});
    slackTask_ = problem.add(slack_ == 0., tvm::task_dynamics::None(),
                             {tvm::requirements::PriorityLevel(1), tvm::requirements::Weight(weight_)});
  }
}

void DCMBarrierConstraint::removeFromSolverImpl(QPSolver & solver)
{
  auto & problem = tvm_solver(solver).problem();
  for(auto * t : {&barrier_, &slackBound_, &slackTask_})
  {
    if(*t)
    {
      problem.remove(**t);
      t->reset();
    }
  }
}

} // namespace mc_solver
