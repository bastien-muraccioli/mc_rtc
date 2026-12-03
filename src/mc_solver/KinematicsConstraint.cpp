/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_solver/KinematicsConstraint.h>

#include <mc_solver/TasksQPSolver.h>

#include <Tasks/Bounds.h>
#include <Tasks/QPConstr.h>

#include <array>

#include "TVMKinematicsConstraint.h"

#include <mc_tvm/DerivativeFunction.h>

namespace mc_solver
{

static mc_rtc::void_ptr initialize_tasks(const mc_rbdyn::Robots & robots, unsigned int robotIndex, double timeStep)
{
  const mc_rbdyn::Robot & robot = robots.robot(robotIndex);
  tasks::QBound qBound(robot.ql(), robot.qu());
  tasks::AlphaDBound aDBound(robot.al(), robot.au());
  tasks::AlphaDDBound aDDBound(robot.jl(), robot.ju());
  return mc_rtc::make_void_ptr<tasks::qp::JointLimitsConstr>(robots.mbs(), static_cast<int>(robotIndex), qBound,
                                                             aDBound, aDDBound, timeStep);
}

TVMKinematicsConstraint::TVMKinematicsConstraint(const mc_rbdyn::Robot & robot,
                                                 const std::array<double, 3> & damper,
                                                 double vp)
: robot_(robot), damper_(damper), damperSecond_({0.0, 0.0, 0.0, 0.0, 0.0}), velocityPercent_(vp)
{
}

TVMKinematicsConstraint::TVMKinematicsConstraint(const mc_rbdyn::Robot & robot,
                                                 const std::array<double, 5> & damperSecond,
                                                 double vp)
: robot_(robot), damper_({0.0, 0.0, 0.0}), damperSecond_(damperSecond), velocityPercent_(vp)
{
}

void TVMKinematicsConstraint::addToSolver(mc_solver::TVMQPSolver & solver)
{
  bool useCBF = damperSecond_[3] > 1 - 1e-9; // m overDamping >= 1.0

  auto & tvm_robot = robot_.tvmRobot();
  /** Joint limits */
  int startParam = tvm_robot.qFloatingBase()->size();
  auto nParams = tvm_robot.qJoints()->size();
  auto ql = tvm_robot.limits().ql.segment(startParam, nParams);
  auto qu = tvm_robot.limits().qu.segment(startParam, nParams);

  double diGain = useCBF ? damperSecond_[0] : damper_[0];
  double dsGain = useCBF ? damperSecond_[1] : damper_[1];
  Eigen::VectorXd di = diGain * (qu - ql);
  Eigen::VectorXd ds = dsGain * (qu - ql);
  for(int i = 0; i < nParams; ++i)
  {
    if(std::isinf(di(i)))
    {
      di(i) = 0.01;
      ds(i) = 0.005;
    }
  }

  // Row names of the monitored constraints (TVMQPSolver::monitorConstraint)
  const auto dofs = TVMQPSolver::dofNames(robot_, false);

  /** Velocity limits */
  int startDof = tvm_robot.qFloatingBase()->space().tSize();
  auto nDof = tvm_robot.qJoints()->space().tSize();
  auto vl = tvm_robot.limits().vl.segment(startDof, nDof) * velocityPercent_;
  auto vu = tvm_robot.limits().vu.segment(startDof, nDof) * velocityPercent_;

  const auto name = fmt::format("kinematics_{}", robot_.name());
  auto reqs = [&](const ConstraintPart & part, const char * partName)
  { return solver.constraintRequirements(fmt::format("{}/{}", name, partName), part.priority, true); };
  // Check the settings of every part before changing the problem
  for(const auto & [part, partName] :
      {std::make_pair(&parts_.position, "position"), std::make_pair(&parts_.velocity, "velocity"),
       std::make_pair(&parts_.acceleration, "acceleration"), std::make_pair(&parts_.jerk, "jerk")})
  {
    if(part->enabled) { reqs(*part, partName); }
  }

  /** Joint limits */
  if(parts_.position.enabled)
  {
    auto damper =
        useCBF
            ? tvm::task_dynamics::VelocityDamper(solver.dt(), {di, ds, Eigen::VectorXd::Constant(nParams, 1, 0),
                                                               Eigen::VectorXd::Constant(nParams, 1, damperSecond_[2]),
                                                               Eigen::VectorXd::Constant(nParams, 1, damperSecond_[3]),
                                                               Eigen::VectorXd::Constant(nParams, 1, damperSecond_[4])})
            : tvm::task_dynamics::VelocityDamper(solver.dt(), {di, ds, Eigen::VectorXd::Constant(nParams, 1, 0),
                                                               Eigen::VectorXd::Constant(nParams, 1, damper_[2])});
    auto jl = solver.problem().add(ql <= tvm_robot.qJoints() <= qu, damper, reqs(parts_.position, "position"));
    constraints_.push_back(jl);
    solver.monitorConstraint(name + "/position", jl, dofs);
  }

  /** Velocity limits */
  if(parts_.velocity.enabled)
  {
    auto vL = solver.problem().add(vl <= tvm::dot(tvm_robot.qJoints()) <= vu,
                                   tvm::task_dynamics::Proportional(useCBF ? damperSecond_[4] : 1 / solver.dt()),
                                   reqs(parts_.velocity, "velocity"));
    constraints_.push_back(vL);
    solver.monitorConstraint(name + "/velocity", vL, dofs);
  }

  /** Acceleration limits */
  if(parts_.acceleration.enabled)
  {
    auto al = tvm_robot.limits().al.segment(startDof, nDof);
    auto au = tvm_robot.limits().au.segment(startDof, nDof);
    auto aL = solver.problem().add(al <= tvm::dot(tvm_robot.qJoints(), 2) <= au, tvm::task_dynamics::None{},
                                   reqs(parts_.acceleration, "acceleration"));
    constraints_.push_back(aL);
    solver.monitorConstraint(name + "/acceleration", aL, dofs);
  }
  /** Mimic constraints */
  for(const auto & m : tvm_robot.mimics())
  {
    Eigen::DenseIndex startIdx = 0;
    const auto & leader = m.first;
    const auto & followers = m.second.first;
    const auto & mimicMult = m.second.second;
    for(const auto & f : followers)
    {
      Eigen::MatrixXd A = mimicMult.segment(startIdx, f->size());
      auto mimic = solver.problem().add(A * tvm::dot(leader, 2) - tvm::dot(f, 2) == 0., tvm::task_dynamics::None{},
                                        {tvm::requirements::PriorityLevel(0)});
      solver.problem().add(tvm::hint::Substitution(solver.problem().constraint(*mimic), tvm::dot(f, 2),
                                                   tvm::constant::fullRank, tvm::hint::internal::DiagonalCalculator{}));
      mimics_constraints_.push_back(mimic);
      solver.monitorConstraint(fmt::format("kinematics_{}/mimic_{}", robot_.name(), f->name()), mimic);
      startIdx += f->size();
    }
  }

  /** Jerk limits */
  if(parts_.jerk.enabled)
  {
    auto jl = tvm_robot.limits().jl.segment(startDof, nDof);
    auto ju = tvm_robot.limits().ju.segment(startDof, nDof);
    mc_tvm::DerivativeFunctionPtr jerk_fn =
        std::make_shared<mc_tvm::DerivativeFunction>(robot_, solver.dt(), tvm::dot(tvm_robot.qJoints(), 2));
    auto jL = solver.problem().add(jl <= jerk_fn <= ju, tvm::task_dynamics::None{}, reqs(parts_.jerk, "jerk"));
    constraints_.push_back(jL);
    solver.monitorConstraint(name + "/jerk", jL, dofs);
  }
}

void TVMKinematicsConstraint::removeFromSolver(mc_solver::TVMQPSolver & solver)
{
  for(auto & c : mimics_constraints_)
  {
    solver.problem().removeSubstitutionFor(*solver.problem().constraint(*c));
    solver.problem().remove(*c);
  }
  for(auto & c : constraints_) { solver.problem().remove(*c); }
  constraints_.clear();
  mimics_constraints_.clear();
}

static mc_rtc::void_ptr initialize_tvm(const mc_rbdyn::Robot & robot,
                                       const std::array<double, 5> & damperSecond,
                                       double vp)
{ return mc_rtc::make_void_ptr<TVMKinematicsConstraint>(robot, damperSecond, vp); }

static mc_rtc::void_ptr initialize_tvm(const mc_rbdyn::Robot & robot, const std::array<double, 3> & damper, double vp)
{ return mc_rtc::make_void_ptr<TVMKinematicsConstraint>(robot, damper, vp); }

static mc_rtc::void_ptr initialize_tvm(const mc_rbdyn::Robot & robot)
{ return initialize_tvm(robot, std::array<double, 3>{0.1, 0.01, 0.5}, 0.5); }

static mc_rtc::void_ptr initialize(QPSolver::Backend backend,
                                   const mc_rbdyn::Robots & robots,
                                   unsigned int robotIndex,
                                   double timeStep)
{
  switch(backend)
  {
    case QPSolver::Backend::Tasks:
      return initialize_tasks(robots, robotIndex, timeStep);
    case QPSolver::Backend::TVM:
      return initialize_tvm(robots.robot(robotIndex));
    default:
      mc_rtc::log::error_and_throw("[KinematicsConstraint] Not implemented for solver backend: {}", backend);
  }
}

static mc_rtc::void_ptr initialize(QPSolver::Backend backend,
                                   const mc_rbdyn::Robots & robots,
                                   unsigned int robotIndex,
                                   const std::array<double, 5> & damperSecond,
                                   double velocityPercent)
{
  switch(backend)
  {
    case QPSolver::Backend::TVM:
      return initialize_tvm(robots.robot(robotIndex), damperSecond, velocityPercent);
    default:
      mc_rtc::log::error_and_throw("[KinematicsConstraint] Not implemented for solver backend: {}", backend);
  }
}

KinematicsConstraint::KinematicsConstraint(const mc_rbdyn::Robots & robots, unsigned int robotIndex, double timeStep)
: constraint_(initialize(backend_, robots, robotIndex, timeStep))
{
}

KinematicsConstraint::KinematicsConstraint(const mc_rbdyn::Robots & robots,
                                           unsigned int robotIndex,
                                           const std::array<double, 5> & damperSecond,
                                           double velocityPercent,
                                           bool activateConstraints)
: constraint_(initialize(backend_, robots, robotIndex, damperSecond, velocityPercent)),
  activateConstraints_(activateConstraints)
{
}

static mc_rtc::void_ptr initialize_tasks(const mc_rbdyn::Robots & robots,
                                         unsigned int robotIndex,
                                         double timeStep,
                                         const std::array<double, 3> & damper,
                                         double velocityPercent)
{
  const mc_rbdyn::Robot & robot = robots.robot(robotIndex);
  tasks::QBound qBound(robot.ql(), robot.qu());
  double percentInter = damper[0];
  double percentSecur = damper[1];
  double offset = damper[2];

  std::vector<std::vector<double>> vl = robot.vl();
  std::vector<std::vector<double>> vu = robot.vu();
  std::vector<std::vector<double>> al = robot.al();
  std::vector<std::vector<double>> au = robot.au();
  std::vector<std::vector<double>> jl = robot.jl();
  std::vector<std::vector<double>> ju = robot.ju();
  for(auto & vi : vl)
  {
    for(auto & v : vi) { v = v * velocityPercent; }
  }
  for(auto & vi : vu)
  {
    for(auto & v : vi) { v = v * velocityPercent; }
  }
  tasks::AlphaBound alphaBound(vl, vu);
  tasks::AlphaDBound alphaDBound(al, au);
  tasks::AlphaDDBound alphaDDBound(jl, ju);

  return mc_rtc::make_void_ptr<tasks::qp::DamperJointLimitsConstr>(robots.mbs(), static_cast<int>(robotIndex), qBound,
                                                                   alphaBound, alphaDBound, alphaDDBound, percentInter,
                                                                   percentSecur, offset, timeStep);
}

static mc_rtc::void_ptr initialize(QPSolver::Backend backend,
                                   const mc_rbdyn::Robots & robots,
                                   unsigned int robotIndex,
                                   double timeStep,
                                   const std::array<double, 3> & damper,
                                   double velocityPercent)
{
  switch(backend)
  {
    case QPSolver::Backend::Tasks:
      return initialize_tasks(robots, robotIndex, timeStep, damper, velocityPercent);
    case QPSolver::Backend::TVM:
      return initialize_tvm(robots.robot(robotIndex), damper, velocityPercent);
    default:
      mc_rtc::log::error_and_throw("[KinematicsConstraint] Not implemented for solver backend: {}", backend);
  }
}

KinematicsConstraint::KinematicsConstraint(const mc_rbdyn::Robots & robots,
                                           unsigned int robotIndex,
                                           double timeStep,
                                           const std::array<double, 3> & damper,
                                           double velocityPercent)
: constraint_(initialize(backend_, robots, robotIndex, timeStep, damper, velocityPercent))
{
}

void KinematicsConstraint::parts(const Parts & parts)
{
  if(inSolver_)
  {
    mc_rtc::log::warning("[KinematicsConstraint] The parts take effect the next time the constraint is added to the "
                         "solver");
  }
  parts_ = parts;
}

void KinematicsConstraint::configure(const mc_rtc::Configuration & config)
{
  auto parts = parts_;
  bool any = parts.position.load(config, "position");
  any = parts.velocity.load(config, "velocity") || any;
  any = parts.acceleration.load(config, "acceleration") || any;
  any = parts.jerk.load(config, "jerk") || any;
  if(any) { this->parts(parts); }
}

void KinematicsConstraint::warnTasksBackendParts(const char * name, bool nonDefault)
{
  if(nonDefault && !tasksBackendWarned_)
  {
    mc_rtc::log::warning("[{}] The parts settings (enabled, priority) are only supported with the TVM backend, ignored",
                         name);
    tasksBackendWarned_ = true;
  }
}

void KinematicsConstraint::addToSolverImpl(mc_solver::QPSolver & solver)
{
  switch(backend_)
  {
    case QPSolver::Backend::Tasks:
      warnTasksBackendParts("KinematicsConstraint", !parts_.position.isDefault() || !parts_.velocity.isDefault()
                                                        || !parts_.acceleration.isDefault()
                                                        || !parts_.jerk.isDefault());
      static_cast<tasks::qp::ConstraintFunction<tasks::qp::Bound> *>(constraint_.get())
          ->addToSolver(solver.robots().mbs(), static_cast<mc_solver::TasksQPSolver &>(solver).solver());
      break;
    case QPSolver::Backend::TVM:
      if(!activateConstraints_) break;
      static_cast<TVMKinematicsConstraint *>(constraint_.get())->parts_ = parts_;
      static_cast<TVMKinematicsConstraint *>(constraint_.get())->addToSolver(tvm_solver(solver));
      break;
    default:
      break;
  }
}

void KinematicsConstraint::removeFromSolverImpl(mc_solver::QPSolver & solver)
{
  switch(backend_)
  {
    case QPSolver::Backend::Tasks:
      static_cast<tasks::qp::ConstraintFunction<tasks::qp::Bound> *>(constraint_.get())
          ->removeFromSolver(static_cast<mc_solver::TasksQPSolver &>(solver).solver());
      break;
    case QPSolver::Backend::TVM:
      static_cast<TVMKinematicsConstraint *>(constraint_.get())->removeFromSolver(tvm_solver(solver));
      break;
    default:
      break;
  }
}

} // namespace mc_solver
