/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_solver/TVMQPSolver.h>

#include <mc_solver/ContactConstraint.h>
#include <mc_solver/DynamicsConstraint.h>

#include <mc_tasks/MetaTask.h>

#include <mc_tvm/ContactFunction.h>
#include <mc_tvm/Robot.h>

#include <mc_rtc/gui/Force.h>
#include <mc_rtc/gui/Label.h>
#include <mc_rtc/gui/Table.h>

#include <tvm/solver/defaultLeastSquareSolver.h>
#include <tvm/supported_solvers.h>
#ifdef TVM_USE_LEXLS
#  include <tvm/solver/LexLSHierarchicalLeastSquareSolver.h>
#endif
#include <tvm/task_dynamics/ProportionalDerivative.h>
#include <vector>

#include <RBDyn/FD.h>
#include <RBDyn/NumericalIntegration.h>

namespace mc_solver
{

inline static Eigen::MatrixXd discretizedFrictionCone(double muI)
{
  Eigen::MatrixXd C(4, 3);
  double mu = muI / std::sqrt(2);
  C << Eigen::Matrix2d::Identity(), Eigen::Vector2d::Constant(mu), -Eigen::Matrix2d::Identity(),
      Eigen::Vector2d::Constant(mu);
  return C;
}

TVMQPSolver::TVMQPSolver(mc_rbdyn::RobotsPtr robots, double dt) : QPSolver(robots, dt, Backend::TVM)
{ makeWeightedSolver(); }

TVMQPSolver::TVMQPSolver(double dt) : QPSolver(dt, Backend::TVM)
{ makeWeightedSolver(); }

void TVMQPSolver::makeWeightedSolver()
{
  relaxed_ = false;
  softFallback_ = false;
  // Main scheme (hard inequalities first if hardFirst) and soft fallback
  auto makeSchemes = [this](const auto & solverOptions)
  {
    const bool hardFirst = softOptions_.hardFirst;
    auto schemeOptions = tvm::scheme::WeightedLeastSquaresOptions().scalarSlack(
        softOptions_.slack == SoftConstraintsOptions::Slack::Constraint);
    solver_ = std::make_unique<tvm::scheme::WeightedLeastSquares>(
        solverOptions, tvm::scheme::WeightedLeastSquaresOptions(schemeOptions).softInequalities(!hardFirst));
    if(hardFirst) { softSolver_ = std::make_unique<tvm::scheme::WeightedLeastSquares>(solverOptions, schemeOptions); }
    else
    {
      softSolver_.reset();
    }
  };
  if(weightedSolver_ == WeightedSolver::Default)
  {
    makeSchemes(tvm::solver::DefaultLSSolverOptions{});
    return;
  }
#ifdef TVM_USE_PROXQP
  const auto & o = proxqpOptions_;
  tvm::solver::ProxQPLSSolverOptions options;
  options.elastic(o.elastic)
      .eps_abs(o.epsAbs)
      .max_iter(o.maxIter)
      .max_iter_in(o.maxIterIn)
      .warmStart(o.warmStart)
      .elasticDualTolerance(o.elasticDualTolerance)
      .rho(o.rho)
      .relativeDamping(o.relativeDamping)
      .normalizeCost(o.normalizeCost)
      .updatePreconditioner(o.updatePreconditioner);
  makeSchemes(options);
#else
  mc_rtc::log::error_and_throw("[TVMQPSolver] The ProxQP solver needs TVM built with ProxQP (TVM_WITH_PROXQP)");
#endif
}

void TVMQPSolver::weightedSolver(WeightedSolver s)
{
  if(s == weightedSolver_ && solver_) { return; }
  auto previous = weightedSolver_;
  weightedSolver_ = s;
  try
  {
    makeWeightedSolver();
  }
  catch(...)
  {
    weightedSolver_ = previous;
    throw;
  }
}

void TVMQPSolver::weightedSolver(const std::string & name)
{
  if(name == "default") { weightedSolver(WeightedSolver::Default); }
  else if(name == "proxqp") { weightedSolver(WeightedSolver::ProxQP); }
  else
  {
    mc_rtc::log::error_and_throw("[TVMQPSolver] Unknown weighted solver {}, expected default or proxqp", name);
  }
}

void TVMQPSolver::proxqpOptions(const ProxQPOptions & options)
{
  if(options.epsAbs <= 0)
  {
    mc_rtc::log::error_and_throw("[TVMQPSolver] eps_abs must be > 0 (got {})", options.epsAbs);
  }
  if(options.maxIter <= 0)
  {
    mc_rtc::log::error_and_throw("[TVMQPSolver] max_iter must be > 0 (got {})", options.maxIter);
  }
  if(options.maxIterIn <= 0)
  {
    mc_rtc::log::error_and_throw("[TVMQPSolver] max_iter_in must be > 0 (got {})", options.maxIterIn);
  }
  if(options.rho <= 0) { mc_rtc::log::error_and_throw("[TVMQPSolver] rho must be > 0 (got {})", options.rho); }
  if(options.relativeDamping < 0)
  {
    mc_rtc::log::error_and_throw("[TVMQPSolver] relative_damping must be >= 0 (got {})", options.relativeDamping);
  }
  proxqpOptions_ = options;
  // The computation data of the problem is created with the solver: a new scheme rebuilds it at the next solve
  if(weightedSolver_ == WeightedSolver::ProxQP) { makeWeightedSolver(); }
}

void TVMQPSolver::proxqpOptions(const mc_rtc::Configuration & config)
{
  auto options = proxqpOptions_;
  config("elastic", options.elastic);
  config("eps_abs", options.epsAbs);
  config("max_iter", options.maxIter);
  config("max_iter_in", options.maxIterIn);
  config("warm_start", options.warmStart);
  config("elastic_dual_tolerance", options.elasticDualTolerance);
  config("rho", options.rho);
  config("relative_damping", options.relativeDamping);
  config("normalize_cost", options.normalizeCost);
  config("update_preconditioner", options.updatePreconditioner);
  proxqpOptions(options);
}

void TVMQPSolver::updateRelaxed()
{
  bool relaxed = softFallback_;
#ifdef TVM_USE_PROXQP
  if(weightedSolver_ == WeightedSolver::ProxQP)
  {
    const auto & scheme = softFallback_ ? *softSolver_ : *solver_;
    relaxed = relaxed || static_cast<const tvm::solver::ProxQPLeastSquareSolver &>(scheme.solver(problem_)).relaxed();
  }
#endif
  if(relaxed != relaxed_)
  {
    if(softFallback_)
    {
      mc_rtc::log::warning("[TVMQPSolver] Infeasible constraints: the soft constraints (priority > 0) are relaxed");
    }
    else if(relaxed) { mc_rtc::log::warning("[TVMQPSolver] Infeasible constraints: the QP solution is relaxed"); }
    else
    {
      mc_rtc::log::info("[TVMQPSolver] The constraints are feasible again");
    }
  }
  relaxed_ = relaxed;
  if(logger_ && logger_.get() != relaxedLogger_)
  {
    logger_->addLogEntry("QPSolver_relaxed", &relaxed_, [this]() { return relaxed_; });
    relaxedLogger_ = logger_.get();
  }
}

bool TVMQPSolver::hasSoftInequalities() const
{
  for(const auto & c : problem_.constraints())
  {
    if(!c.constraint->isEquality() && c.requirements->priorityLevel().value() > 0) { return true; }
  }
  return false;
}

void TVMQPSolver::scheme(Scheme s)
{
  // The inequality constraints at a priority > 0 are soft constraints with the weighted scheme
  if(s == Scheme::Hierarchical && !hlsSolver_) { makeHierarchicalSolver(); }
  scheme_ = s;
}

void TVMQPSolver::softConstraints(const SoftConstraintsOptions & options)
{
  if(!(options.weight > 0))
  {
    mc_rtc::log::error_and_throw("[TVMQPSolver] soft_constraints: weight must be > 0 (got {})", options.weight);
  }
  const bool rebuild = options.hardFirst != softOptions_.hardFirst || options.slack != softOptions_.slack;
  softOptions_ = options;
  if(rebuild) { makeWeightedSolver(); }
}

void TVMQPSolver::softConstraints(const mc_rtc::Configuration & config)
{
  auto options = softOptions_;
  config("weight", options.weight);
  config("hard_first", options.hardFirst);
  if(auto slack = config.find("slack"))
  {
    const std::string s = *slack;
    if(s == "constraint") { options.slack = SoftConstraintsOptions::Slack::Constraint; }
    else if(s == "row") { options.slack = SoftConstraintsOptions::Slack::Row; }
    else
    {
      mc_rtc::log::error_and_throw("[TVMQPSolver] soft_constraints: unknown slack {}, expected constraint or row", s);
    }
  }
  softConstraints(options);
}

void TVMQPSolver::makeHierarchicalSolver()
{
#ifdef TVM_USE_LEXLS
  tvm::solver::LexLSHLSSolverOptions options;
  options.warmStart(hlsOptions_.warmStart);
  options.max_number_of_factorizations(static_cast<LexLS::Index>(hlsOptions_.maxFactorizations));
  hlsSolver_ = std::make_unique<tvm::scheme::HierarchicalLeastSquares>(options);
#else
  mc_rtc::log::error_and_throw("[TVMQPSolver] The hierarchical scheme needs TVM built with LexLS (TVM_WITH_LEXLS)");
#endif
}

void TVMQPSolver::hierarchicalOptions(const HierarchicalOptions & options)
{
  if(options.maxFactorizations <= 0)
  {
    mc_rtc::log::error_and_throw("[TVMQPSolver] max_factorizations must be > 0 (got {})", options.maxFactorizations);
  }
  hlsOptions_ = options;
  // The computation data of the problem is created with the solver: a new scheme rebuilds it at the next solve
  if(hlsSolver_) { makeHierarchicalSolver(); }
}

void TVMQPSolver::hierarchicalOptions(const mc_rtc::Configuration & config)
{
  auto options = hlsOptions_;
  config("warm_start", options.warmStart);
  config("max_factorizations", options.maxFactorizations);
  hierarchicalOptions(options);
}

void TVMQPSolver::scheme(const std::string & name)
{
  if(name == "weighted") { scheme(Scheme::Weighted); }
  else if(name == "hierarchical") { scheme(Scheme::Hierarchical); }
  else
  {
    mc_rtc::log::error_and_throw("[TVMQPSolver] Unknown scheme {}, expected weighted or hierarchical", name);
  }
}

tvm::requirements::SolvingRequirements TVMQPSolver::constraintRequirements(const std::string & name,
                                                                           int priority,
                                                                           bool inequality) const
{
  if(priority < 0) { mc_rtc::log::error_and_throw("[TVMQPSolver] {}: priority must be >= 0, got {}", name, priority); }
  if(inequality && priority > 0)
  {
    return {tvm::requirements::PriorityLevel(priority), tvm::requirements::Weight(softOptions_.weight)};
  }
  return {tvm::requirements::PriorityLevel(priority)};
}

std::string ConstraintStatus::activeRows() const
{
  std::string out;
  for(Eigen::Index i = 0; i < active.size(); ++i)
  {
    if(active(i) == 0) { continue; }
    if(!out.empty()) { out += ", "; }
    out += rows[static_cast<size_t>(i)] + (active(i) < 0 ? " (lower)" : " (upper)");
  }
  return out;
}

void TVMQPSolver::monitorConstraint(const std::string & name,
                                    const tvm::TaskWithRequirementsPtr & task,
                                    std::vector<std::string> rows)
{
  if(!task) { return; }
  auto it = std::find_if(monitored_.begin(), monitored_.end(),
                         [&](const auto & m) { return m->status.name == name || m->task == task; });
  auto m = it != monitored_.end() ? *it : monitored_.emplace_back(std::make_shared<MonitoredConstraint>());
  if(m->logged && m->status.name != name) { removeMonitorLog(*m); }
  m->task = task;
  m->status.name = name;
  m->status.rows = std::move(rows);
  if(monitorLog_ && !m->logged) { addMonitorLog(*m); }
}

std::vector<std::string> TVMQPSolver::dofNames(const mc_rbdyn::Robot & robot, bool floatingBase)
{
  std::vector<std::string> names;
  const auto & mb = robot.mb();
  const bool hasFloatingBase = mb.nrJoints() > 0 && mb.joint(0).type() == rbd::Joint::Free;
  for(int i = 0; i < mb.nrJoints(); ++i)
  {
    const auto & j = mb.joint(i);
    if(i == 0 && hasFloatingBase && !floatingBase) { continue; }
    if(j.dof() == 1) { names.push_back(j.name()); }
    else
    {
      for(int k = 0; k < j.dof(); ++k) { names.push_back(fmt::format("{}_{}", j.name(), k)); }
    }
  }
  return names;
}

void TVMQPSolver::monitorConstraints(bool log, bool gui, double tolerance)
{
  monitorTolerance_ = tolerance;
  if(log != monitorLog_)
  {
    monitorLog_ = log;
    for(auto & m : monitored_)
    {
      if(log) { addMonitorLog(*m); }
      else
      {
        removeMonitorLog(*m);
      }
    }
  }
  if(gui != monitorGui_)
  {
    monitorGui_ = gui;
    if(gui) { addMonitorGui(); }
    else
    {
      removeMonitorGui();
    }
  }
}

void TVMQPSolver::monitorConstraints(const mc_rtc::Configuration & config)
{
  bool log = monitorLog_;
  bool gui = monitorGui_;
  double tolerance = monitorTolerance_;
  config("log", log);
  config("gui", gui);
  config("tolerance", tolerance);
  monitorConstraints(log, gui, tolerance);
}

std::vector<ConstraintStatus> TVMQPSolver::constraintsStatus() const
{
  std::vector<ConstraintStatus> out;
  if(!monitoringConstraints()) { return out; }
  out.reserve(monitored_.size());
  for(const auto & m : monitored_) { out.push_back(m->status); }
  return out;
}

void TVMQPSolver::updateConstraintsStatus()
{
  // Bounds this large are infinite (the TVM schemes use tvm::constant::big_number for unbounded rows)
  constexpr double infinity = 1e15;
  for(auto it = monitored_.begin(); it != monitored_.end();)
  {
    auto & m = **it;
    auto c = problem_.constraintNoThrow(*m.task);
    if(!c)
    {
      // The task left the problem
      removeMonitorLog(m);
      it = monitored_.erase(it);
      continue;
    }
    auto & s = m.status;
    const auto n = c->size();
    Eigen::VectorXd value = Eigen::VectorXd::Zero(n);
    for(const auto & x : c->variables()) { value += c->jacobian(*x) * x->value(); }
    auto rhs = [&](const Eigen::VectorXd & b) -> Eigen::VectorXd
    {
      switch(c->rhs())
      {
        case tvm::constraint::RHS::AS_GIVEN:
          return b;
        case tvm::constraint::RHS::OPPOSITE:
          return -b;
        default:
          return Eigen::VectorXd::Zero(n);
      }
    };
    Eigen::VectorXd lb = Eigen::VectorXd::Constant(n, -std::numeric_limits<double>::infinity());
    Eigen::VectorXd ub = Eigen::VectorXd::Constant(n, std::numeric_limits<double>::infinity());
    s.equality = false;
    switch(c->type())
    {
      case tvm::constraint::Type::EQUAL:
        lb = ub = rhs(c->e());
        s.equality = true;
        break;
      case tvm::constraint::Type::GREATER_THAN:
        lb = rhs(c->l());
        break;
      case tvm::constraint::Type::LOWER_THAN:
        ub = rhs(c->u());
        break;
      case tvm::constraint::Type::DOUBLE_SIDED:
        lb = rhs(c->l());
        ub = rhs(c->u());
        break;
    }
    s.priority = problem_.constraintWithRequirements(*m.task).requirements->priorityLevel().value();
    if(s.rows.size() != static_cast<size_t>(n))
    {
      s.rows.resize(static_cast<size_t>(n));
      for(int i = 0; i < n; ++i)
      {
        if(s.rows[static_cast<size_t>(i)].empty()) { s.rows[static_cast<size_t>(i)] = std::to_string(i); }
      }
    }
    s.active.setZero(n);
    s.violation.setZero(n);
    s.nActive = 0;
    for(int i = 0; i < n; ++i)
    {
      const double v = value(i);
      const bool hasLower = std::isfinite(lb(i)) && lb(i) > -infinity;
      const bool hasUpper = std::isfinite(ub(i)) && ub(i) < infinity;
      if(hasLower) { s.violation(i) += std::max(lb(i) - v, 0.0); }
      if(hasUpper) { s.violation(i) += std::max(v - ub(i), 0.0); }
      if(s.equality) { continue; }
      const double tolL = monitorTolerance_ * std::max(1.0, std::abs(lb(i)));
      const double tolU = monitorTolerance_ * std::max(1.0, std::abs(ub(i)));
      if(hasLower && hasUpper && ub(i) - lb(i) <= std::min(tolL, tolU)) { continue; } // fixed row
      if(hasLower && v - lb(i) <= tolL) { s.active(i) = -1; }
      else if(hasUpper && ub(i) - v <= tolU) { s.active(i) = 1; }
      if(s.active(i) != 0) { ++s.nActive; }
    }
    s.maxViolation = n > 0 ? s.violation.maxCoeff() : 0.0;
    ++it;
  }
}

void TVMQPSolver::addMonitorLog(MonitoredConstraint & m)
{
  if(!logger_ || m.logged) { return; }
  auto it = std::find_if(monitored_.begin(), monitored_.end(), [&](const auto & ptr) { return ptr.get() == &m; });
  if(it == monitored_.end()) { return; }
  auto ptr = *it; // keeps the entry alive in the callbacks
  const auto prefix = "QPConstraint_" + m.status.name;
  logger_->addLogEntry(prefix + "_active", &m, [ptr]() -> const Eigen::VectorXd & { return ptr->status.active; });
  logger_->addLogEntry(prefix + "_violation", &m, [ptr]() -> const Eigen::VectorXd & { return ptr->status.violation; });
  logger_->addLogEntry(prefix + "_nActive", &m, [ptr]() { return ptr->status.nActive; });
  logger_->addLogEntry(prefix + "_maxViolation", &m, [ptr]() { return ptr->status.maxViolation; });
  m.logged = true;
}

void TVMQPSolver::removeMonitorLog(MonitoredConstraint & m)
{
  if(!logger_ || !m.logged) { return; }
  logger_->removeLogEntries(&m);
  m.logged = false;
}

void TVMQPSolver::addMonitorGui()
{
  if(!gui_) { return; }
  gui_->addElement(this, {"Solver", "Constraints"},
                   mc_rtc::gui::Label("Active rows",
                                      [this]()
                                      {
                                        int n = 0;
                                        for(const auto & m : monitored_) { n += m->status.nActive; }
                                        return n;
                                      }),
                   mc_rtc::gui::Table("Constraints",
                                      {"Constraint", "Priority", "Active", "Max violation", "Active rows"},
                                      [this]()
                                      {
                                        std::vector<std::vector<std::string>> data;
                                        for(const auto & m : monitored_)
                                        {
                                          const auto & s = m->status;
                                          data.push_back({s.name, std::to_string(s.priority),
                                                          fmt::format("{}/{}", s.nActive, s.active.size()),
                                                          fmt::format("{:.3g}", s.maxViolation), s.activeRows()});
                                        }
                                        return data;
                                      }));
}

void TVMQPSolver::removeMonitorGui()
{
  if(!gui_) { return; }
  gui_->removeElements(this);
}

size_t TVMQPSolver::getContactIdx(const mc_rbdyn::Contact & contact)
{
  for(size_t i = 0; i < contacts_.size(); ++i)
  {
    if(contacts_[i] == contact) { return i; }
  }
  return contacts_.size();
}

void TVMQPSolver::setContacts(ControllerToken, const std::vector<mc_rbdyn::Contact> & contacts)
{
  for(const auto & c : contacts) { addContact(c); }
  size_t i = 0;
  for(auto it = contacts_.begin(); it != contacts_.end();)
  {
    const auto & c = *it;
    if(std::find(contacts.begin(), contacts.end(), c) == contacts.end())
    {
      const std::string & r1 = robots().robot(c.r1Index()).name();
      const std::string & r1S = c.r1Surface()->name();
      const std::string & r2 = robots().robot(c.r2Index()).name();
      const std::string & r2S = c.r2Surface()->name();
      logger_->removeLogEntry("contact_" + r1 + "::" + r1S + "_" + r2 + "::" + r2S);
      if(gui_) { gui_->removeElement({"Contacts", "Forces"}, fmt::format("{}::{}/{}::{}", r1, r1S, r2, r2S)); }
      it = removeContact(i);
    }
    else
    {
      ++i;
      ++it;
    }
  }
}

const sva::ForceVecd TVMQPSolver::desiredContactForce(const mc_rbdyn::Contact & id) const
{
  const auto & r1 = robot(id.r1Index());
  auto it1 = dynamics_.find(r1.name());
  if(it1 != dynamics_.end()) { return it1->second->dynamicFunction().contactForce(r1.frame(id.r1Surface()->name())); }
  const auto & r2 = robot(id.r2Index());
  auto it2 = dynamics_.find(r2.name());
  if(it2 != dynamics_.end()) { return it2->second->dynamicFunction().contactForce(r2.frame(id.r2Surface()->name())); }
  return sva::ForceVecd::Zero();
}

double TVMQPSolver::solveTime()
{ return solve_dt_.count(); }

double TVMQPSolver::solveAndBuildTime()
{ return solve_dt_.count(); }

bool TVMQPSolver::run_impl(FeedbackType fType)
{
  if(fType != FeedbackType::OpenLoopWithRealFloatingBase && lowPassFilterStateInitialized_)
  {
    lowPassFilterStateInitialized_ = false;
  }

  switch(fType)
  {
    case FeedbackType::None:
      return runOpenLoop();
    case FeedbackType::OpenLoopWithRealFloatingBase:
      return runOpenLoopWithRealFloatingBase();
    case FeedbackType::Joints:
      return runJointsFeedback(false);
    case FeedbackType::JointsWVelocity:
      return runJointsFeedback(true);
    case FeedbackType::ObservedRobots:
      return runClosedLoop(true);
    case FeedbackType::ClosedLoopIntegrateReal:
      return runClosedLoop(false);
    default:
      mc_rtc::log::error("FeedbackType set to unknown value");
      return false;
  }
}

bool TVMQPSolver::runCommon()
{
  for(auto & c : constraints_) { c->update(*this); }
  for(auto & t : metaTasks_)
  {
    t->update(*this);
    t->incrementIterInSolver();
  }
  auto start_t = mc_rtc::clock::now();
  bool r = false;
  softFallback_ = false;
  if(scheme_ == Scheme::Hierarchical) { r = hlsSolver_->solve(problem_); }
  else
  {
    r = solver_->solve(problem_);
    // Hard inequalities first: the soft version is only solved if they make the problem infeasible
    if(!r && softSolver_ && hasSoftInequalities())
    {
      r = softSolver_->solve(problem_);
      softFallback_ = r;
    }
  }
  solve_dt_ = mc_rtc::clock::now() - start_t;
  if(scheme_ == Scheme::Weighted) { updateRelaxed(); }
  else
  {
    relaxed_ = false;
  }
  if(r && monitoringConstraints()) { updateConstraintsStatus(); }
  return r;
}

bool TVMQPSolver::runOpenLoop()
{
  if(runCommon())
  {
    for(auto & robot : *robots_p)
    {
      auto & mb = robot.mb();
      if(mb.nrDof() > 0) { updateRobot(robot); }
    }
    return true;
  }
  return false;
}

bool TVMQPSolver::runOpenLoopWithRealFloatingBase()
{
  std::vector<std::vector<std::vector<double>>> prevAlphaD(robots().size());
  for(size_t r = 0; r < robots().size(); ++r)
  {
    auto & robot = robots_p->robot(r);
    if(robot.mb().nrDof() == 0) { continue; }
    if(robot.mb().joint(0).type() != rbd::Joint::Free) { continue; }

    const auto & realRobot = realRobots().robot(r);
    // if(openLoopRealFBlowPassFilterActive && lowPassFilterStateInitialized_)
    // {
    //   robot.q() = qPrev_;
    //   robot.alpha() = alphaPrev_;
    // }

    robot.q()[0] = realRobot.q()[0];
    robot.alpha()[0] = realRobot.alpha()[0];
    robot.forwardKinematics();
    robot.forwardVelocity();
    robot.forwardAcceleration();
  }

  if(!runCommon()) { return false; }

  for(size_t r = 0; r < robots().size(); ++r)
  {
    auto & robot = robots_p->robot(r);
    if(robot.mb().nrDof() == 0) { continue; }
    auto & tvm_robot = robot.tvmRobot();
    rbd::vectorToParam(tvm_robot.tau()->value(), robot.jointTorque());
    rbd::vectorToParam(tvm_robot.alphaD()->value(), robot.alphaD());

    const auto & joints = robot.mb().joints();

    // if(openLoopRealFBlowPassFilterActive)
    // {
    //   if(!lowPassFilterStateInitialized_)
    //   {
    //     alphaDFiltered_ = robot.alphaD();
    //     lowPassFilterStateInitialized_ = true;
    //   }
    //   else
    //   {
    //     double fc_max = 0.5*(1.0 / timeStep); // Nyquist frequency
    //     double fc = std::min(fc_max, nyquistFraction * fc_max);
    //     double alpha = 1 - std::exp(-2 * M_PI * fc * timeStep);

    //     for(std::size_t i = 0; i < joints.size(); ++i)
    //     {
    //       if(joints[i].type() == rbd::Joint::Free) { continue; }

    //       for(std::size_t j = 0; j < std::size_t(joints[i].dof()); ++j)
    //       {
    //         alphaDFiltered_[i][j] = alphaDFiltered_[i][j] + alpha * (robot.alphaD()[i][j] - alphaDFiltered_[i][j]);
    //         robot.alphaD()[i][j] = alphaDFiltered_[i][j];
    //       }
    //     }
    //   }
    // }
    // else
    // {
    //   lowPassFilterStateInitialized_ = false;
    // }

    for(std::size_t i = 0; i < joints.size(); ++i)
    {
      switch(joints[i].type())
      {
        case rbd::Joint::Rev:
        case rbd::Joint::Prism:
        {
          // Semi-implicit (symplectic) Euler: velocity first, then position
          // with the *updated* velocity. This is what gives symplectic Euler
          // its superior energy behaviour over explicit Euler.
          robot.alpha()[i][0] += timeStep * robot.alphaD()[i][0];
          robot.q()[i][0] += timeStep * robot.alpha()[i][0];
          break;
        }

        case rbd::Joint::Free:
        {
          break;
        }

        // Planar, Cylindrical, Spherical, Fixed: no MuJoCo-style symplectic
        // variant implemented here (they don't reduce to the simple
        // "scalar velocity then scalar position" update used above). Rather
        // than silently freezing them, fall back to RBDyn's own adaptive
        // integrator so correctness is preserved even if such a joint
        // appears on a robot in this scene.
        case rbd::Joint::Planar:
        case rbd::Joint::Cylindrical:
        case rbd::Joint::Spherical:
        case rbd::Joint::Fixed:
        default:
        {
          for(std::size_t j = 0; j < std::size_t(joints[i].dof()); ++j)
          {
            robot.alpha()[i][j] += timeStep * robot.alphaD()[i][j];
          }
          rbd::jointIntegration(joints[i].type(), robot.alpha()[i], robot.alphaD()[i], timeStep, robot.q()[i]);
          break;
        }
      }
    }

    // Complementary filter q and alpha with realRobot's q and alpha
    // const auto & realRobot = realRobots().robot(r);
    // if(Lp >= 0 && Lv >= 0)
    // {
    //   for(std::size_t i = 0; i < joints.size(); ++i)
    //     {
    //       if(joints[i].type() == rbd::Joint::Free) { continue; }

    //       for(std::size_t j = 0; j < std::size_t(joints[i].dof()); ++j)
    //       {
    //         robot.q()[i][j] += Lp * (robot.q()[i][j] - realRobot.q()[i][j]);
    //         robot.alpha()[i][j] += Lv * (robot.alpha()[i][j] - realRobot.alpha()[i][j]);
    //       }
    //     }
    // }

    if(openLoopRealFBlowPassFilterActive)
    {
      // alphaPrev_ = robot.alpha();
      // qPrev_ = robot.q();
      if(!lowPassFilterStateInitialized_)
      {
        qFiltered_ = robot.q();
        alphaFiltered_ = robot.alpha();
        lowPassFilterStateInitialized_ = true;
      }
      else
      {
        double fc_max = 0.5 * (1.0 / timeStep); // Nyquist frequency
        double fc = std::min(fc_max, nyquistFraction * fc_max);
        double alpha = 1 - std::exp(-2 * M_PI * fc * timeStep);

        for(std::size_t i = 0; i < joints.size(); ++i)
        {
          if(joints[i].type() == rbd::Joint::Free) { continue; }

          for(std::size_t j = 0; j < std::size_t(joints[i].dof()); ++j)
          {
            qFiltered_[i][j] = qFiltered_[i][j] + alpha * (robot.q()[i][j] - qFiltered_[i][j]);
            alphaFiltered_[i][j] = alphaFiltered_[i][j] + alpha * (robot.alpha()[i][j] - alphaFiltered_[i][j]);
            robot.q()[i][j] = qFiltered_[i][j];
            robot.alpha()[i][j] = alphaFiltered_[i][j];
          }
        }
      }
    }
    else
    {
      lowPassFilterStateInitialized_ = false;
    }

    robot.forwardKinematics();
    robot.forwardVelocity();
    robot.forwardAcceleration();
  }

  return true;
}

bool TVMQPSolver::runJointsFeedback(bool wVelocity)
{
  if(control_q_.size() < robots().size())
  {
    prev_encoders_.resize(robots().size());
    encoders_alpha_.resize(robots().size());
    control_q_.resize(robots().size());
    control_alpha_.resize(robots().size());
  }
  for(size_t i = 0; i < robots().size(); ++i)
  {
    auto & robot = robots_p->robot(i);
    control_q_[i] = robot.q();
    control_alpha_[i] = robot.alpha();
    const auto & encoders = robot.encoderValues();
    if(encoders.size())
    {
      // FIXME Not correct for every joint types
      if(prev_encoders_[i].size() == 0)
      {
        prev_encoders_[i] = robot.encoderValues();
        encoders_alpha_[i].resize(prev_encoders_[i].size());
      }
      for(size_t j = 0; j < encoders.size(); ++j)
      {
        encoders_alpha_[i][j] = (encoders[j] - prev_encoders_[i][j]) / timeStep;
        prev_encoders_[i][j] = encoders[j];
      }
      const auto & rjo = robot.module().ref_joint_order();
      for(size_t j = 0; j < rjo.size(); ++j)
      {
        auto jI = robot.jointIndexInMBC(j);
        if(jI == -1) { continue; }
        robot.q()[static_cast<size_t>(jI)][0] = encoders[j];
        if(wVelocity) { robot.alpha()[static_cast<size_t>(jI)][0] = encoders_alpha_[i][j]; }
      }
      robot.forwardKinematics();
      robot.forwardVelocity();
      robot.forwardAcceleration();
    }
  }
  if(runCommon())
  {
    for(size_t i = 0; i < robots_p->size(); ++i)
    {
      auto & robot = robots_p->robot(i);
      if(robot.mb().nrDof() == 0) { continue; }
      robot.q() = control_q_[i];
      robot.alpha() = control_alpha_[i];
      updateRobot(robot);
    }
    return true;
  }
  return false;
}

bool TVMQPSolver::runClosedLoop(bool integrateControlState)
{
  if(control_q_.size() < robots().size())
  {
    control_q_.resize(robots().size());
    control_alpha_.resize(robots().size());
  }

  for(size_t i = 0; i < robots().size(); ++i)
  {
    auto & robot = robots().robot(i);
    const auto & realRobot = realRobots().robot(i);

    // Save old integrator state
    if(integrateControlState)
    {
      control_q_[i] = robot.mbc().q;
      control_alpha_[i] = robot.mbc().alpha;
    }

    // Set robot state from estimator
    robot.mbc().q = realRobot.mbc().q;
    robot.mbc().alpha = realRobot.mbc().alpha;
    robot.forwardKinematics();
    robot.forwardVelocity();
    robot.forwardAcceleration();

    // Update robot with realRobot's external/compenstation torques informations
    robot.setExternalTorques(realRobot.externalTorques());
    robot.setExternalTorquesAcc(realRobot.externalTorquesAcc());
    if(realRobot.compensationTorques())
    {
      robot.setCompensationTorques(realRobot.compensationTorques().value());
      robot.setCompensationTorquesAcc(realRobot.compensationTorquesAcc().value());
    }
  }

  // Solve QP and integrate
  if(runCommon())
  {
    for(size_t i = 0; i < robots_p->size(); ++i)
    {
      auto & robot = robots_p->robot(i);
      if(robot.mb().nrDof() == 0) { continue; }
      if(integrateControlState)
      {
        robot.q() = control_q_[i];
        robot.alpha() = control_alpha_[i];
      }
      updateRobot(robot);
    }
    return true;
  }
  return false;
}

void TVMQPSolver::updateRobot(mc_rbdyn::Robot & robot)
{
  auto & tvm_robot = robot.tvmRobot();
  rbd::vectorToParam(tvm_robot.tau()->value(), robot.jointTorque());
  rbd::vectorToParam(tvm_robot.alphaD()->value(), robot.alphaD());
  robot.eulerIntegration(timeStep);
  robot.forwardKinematics();
  robot.forwardVelocity();
  robot.forwardAcceleration();
}

void TVMQPSolver::addDynamicsConstraint(mc_solver::DynamicsConstraint * dyn)
{
  const auto & r = robot(dyn->robotIndex());
  if(dynamics_.count(r.name()))
  {
    mc_rtc::log::error_and_throw("Only one dynamic constraint can be added for a given robot and {} already has one",
                                 r.name());
  }
  dynamics_[r.name()] = dyn;
  for(size_t i = 0; i < contacts_.size(); ++i)
  {
    const auto & contact = contacts_[i];
    auto & data = contactsData_[i];
    bool isR1 = contact.r1Index() == dyn->robotIndex();
    bool isR2 = contact.r2Index() == dyn->robotIndex();
    if(isR1 || isR2)
    {
      const auto & r1 = robot(contact.r1Index());
      const auto & r2 = robot(contact.r2Index());
      const auto & s1 = *contact.r1Surface();
      const auto & s2 = *contact.r2Surface();
      const auto & f1 = r1.frame(s1.name());
      const auto & f2 = r2.frame(s2.name());
      const auto C = discretizedFrictionCone(contact.friction());
      // FIXME Debug mc_rbdyn::intersection
      // auto s1Points = mc_rbdyn::intersection(s1, s2);
      const auto & s1Points = s1.points();
      if(isR1) { addContactToDynamics(r1.name(), f1, s1Points, data.f1_, data.f1Constraints_, C, 1.0); }
      if(isR2)
      {
        std::vector<sva::PTransformd> s2Points;
        s2Points.reserve(s1Points.size());
        auto X_b2_b1 =
            r1.mbc().bodyPosW[r1.bodyIndexByName(f1.body())] * r2.mbc().bodyPosW[r2.bodyIndexByName(f2.body())].inv();
        for(const auto & X_b1_p : s1Points) { s2Points.push_back(X_b1_p * X_b2_b1); }
        addContactToDynamics(r2.name(), f2, s2Points, data.f2_, data.f2Constraints_, C, -1.0);
      }
    }
  }
}

void TVMQPSolver::removeDynamicsConstraint(mc_solver::ConstraintSet * maybe_dyn)
{
  for(const auto & [r, dyn] : dynamics_)
  {
    if(static_cast<const mc_solver::ConstraintSet *>(dyn) == maybe_dyn)
    {
      return removeDynamicsConstraint(static_cast<mc_solver::DynamicsConstraint *>(maybe_dyn));
    }
  }
}

void TVMQPSolver::removeDynamicsConstraint(mc_solver::DynamicsConstraint * dyn)
{
  const auto & r = robot(dyn->robotIndex());
  dynamics_.erase(r.name());
  for(size_t i = 0; i < contacts_.size(); ++i)
  {
    const auto & contact = contacts_[i];
    auto & data = contactsData_[i];
    auto clearContacts = [&](const std::string & robot, tvm::VariableVector & forces,
                             std::vector<tvm::TaskWithRequirementsPtr> & constraints)
    {
      if(robot != r.name()) { return; }
      for(auto & c : constraints) { problem_.remove(*c); }
      constraints.clear();
      forces = tvm::VariableVector();
    };
    const auto & r1 = robot(contact.r1Index());
    clearContacts(r1.name(), data.f1_, data.f1Constraints_);
    const auto & r2 = robot(contact.r2Index());
    clearContacts(r2.name(), data.f2_, data.f2Constraints_);
  }
}

void TVMQPSolver::addContactToDynamics(const std::string & robot,
                                       const mc_rbdyn::RobotFrame & frame,
                                       const std::vector<sva::PTransformd> & points,
                                       tvm::VariableVector & forces,
                                       std::vector<tvm::TaskWithRequirementsPtr> & constraints,
                                       const Eigen::MatrixXd & frictionCone,
                                       double dir)
{
  auto it = dynamics_.find(robot);
  if(it == dynamics_.end()) { return; }
  if(constraints.size())
  {
    // FIXME Instead of this we should be able to change C
    for(const auto & c : constraints) { problem_.remove(*c); }
    constraints.clear();
  }
  else
  {
    it->second->removeFromSolverImpl(*this);
    auto & dyn = it->second->dynamicFunction();
    forces = dyn.addContact(frame, points, dir);
    it->second->addToSolverImpl(*this);
  }
  for(int i = 0; i < forces.numberOfVariables(); ++i)
  {
    auto & f = forces[i];
    constraints.push_back(problem_.add(dir * frictionCone * f >= 0.0, {tvm::requirements::PriorityLevel(0)}));
    monitorConstraint(fmt::format("friction_{}::{}/point_{}", robot, frame.name(), i), constraints.back());
  }
}

auto TVMQPSolver::addVirtualContactImpl(const mc_rbdyn::Contact & contact) -> std::tuple<size_t, bool>
{
  bool hasWork = false;
  auto idx = getContactIdx(contact);
  if(idx < contacts_.size())
  {
    const auto & oldContact = contacts_[idx];
    if(oldContact.dof() == contact.dof() && oldContact.friction() == contact.friction())
    {
      return std::make_tuple(idx, hasWork);
    }
    hasWork = contact.friction() != oldContact.friction();
    contacts_[idx] = contact;
  }
  else
  {
    hasWork = true;
    contacts_.push_back(contact);
  }
  auto & data = idx < contactsData_.size() ? contactsData_[idx] : contactsData_.emplace_back();
  const auto & r1 = robot(contact.r1Index());
  const auto & r2 = robot(contact.r2Index());
  const auto & f1 = r1.frame(contact.r1Surface()->name());
  const auto & f2 = r2.frame(contact.r2Surface()->name());
  if(!data.contactConstraint_) // New contact
  {
    auto contact_fn = std::make_shared<mc_tvm::ContactFunction>(f1, f2, contact.dof());
    // Check if a contact constraint exists in the QP
    for(const auto & constraint : constraints())
    {
      if(auto contactConstraint = dynamic_cast<mc_solver::ContactConstraint *>(constraint))
      {
        auto contactType = contactConstraint->contactType();
        // Hard constraint (level 0 by default), or a task solved with the other tasks (level 1 by default) when the
        // contact constraint has a weight
        const int priority = contactConstraint->priority();
        tvm::requirements::SolvingRequirements reqs =
            contactConstraint->soft()
                ? tvm::requirements::SolvingRequirements{tvm::requirements::PriorityLevel(priority),
                                                         tvm::requirements::Weight(contactConstraint->weight())}
                : tvm::requirements::SolvingRequirements{tvm::requirements::PriorityLevel(priority)};

        // Add geometric constraint according to the type of the solver contact constraint
        switch(contactType)
        {
          case ContactConstraint::ContactType::Acceleration:
          {
            // Acceleration constraint: the second order dynamics of the contact function, ie the relative acceleration
            // between the frames tracks a reference of zero
            // XXX A non zero reference could be tracked using the tvm::task_dynamics::ReferenceAcceleration for example
            data.contactConstraint_ = problem_.add(contact_fn == 0., tvm::task_dynamics::PD(0., 0.), reqs);
            break;
          }
          case ContactConstraint::ContactType::Velocity:
          {
            // Velocity constraint: the dynamics of the contact function track only the velocity error
            data.contactConstraint_ = problem_.add(contact_fn == 0., tvm::task_dynamics::PD(0., 1.0 / dt()), reqs);
            break;
          }
          case ContactConstraint::ContactType::Position:
          {
            // Position constraint: regular contact function and position error tracking with PD dynamics
            // Using a PD dynamics with these gains basically equates to a one-step to convergence
            data.contactConstraint_ =
                problem_.add(contact_fn == 0., tvm::task_dynamics::PD(1.0 / dt(), 1.0 / dt()), reqs);
            break;
          }

          default:
            mc_rtc::log::error_and_throw("[TVMQPSolver] The geometric contact constraint type is invalid");
            break;
        }
        monitorConstraint(fmt::format("contact_{}::{}/{}::{}", r1.name(), f1.name(), r2.name(), f2.name()),
                          data.contactConstraint_, {"wx", "wy", "wz", "vx", "vy", "vz"});
        // Breaking out of the for loop in case there is more than one contact constraint in the solver
        break;
      }
    }

    logger_->addLogEntry(fmt::format("contact_{}::{}_{}::{}", r1.name(), f1.name(), r2.name(), f2.name()),
                         [this, contact]() { return desiredContactForce(contact); });
    gui_->addElement({"Contacts", "Forces"},
                     mc_rtc::gui::Force(
                         fmt::format("{}::{}/{}::{}", r1.name(), f1.name(), r2.name(), f2.name()), [this, contact]()
                         { return desiredContactForce(contact); }, [&f1]() { return f1.position(); }));
  }
  else
  {
    auto contact_fn = std::static_pointer_cast<mc_tvm::ContactFunction>(data.contactConstraint_->task.function());
    contact_fn->dof(contact.dof());
  }
  return std::make_tuple(idx, hasWork);
}

void TVMQPSolver::addContact(const mc_rbdyn::Contact & contact)
{
  size_t idx = contacts_.size();
  bool hasWork = false;
  std::tie(idx, hasWork) = addVirtualContactImpl(contact);
  if(!hasWork) { return; }
  auto & data = contactsData_[idx];
  const auto & r1 = robot(contact.r1Index());
  const auto & r2 = robot(contact.r2Index());
  const auto & s1 = *contact.r1Surface();
  const auto & s2 = *contact.r2Surface();
  const auto & f1 = r1.frame(s1.name());
  const auto & f2 = r2.frame(s2.name());
  // FIXME Let the user decide how much the friction cone should be discretized
  auto C = discretizedFrictionCone(contact.friction());
  auto addContactForce = [&](const std::string & robot, const mc_rbdyn::RobotFrame & frame,
                             const std::vector<sva::PTransformd> & points, tvm::VariableVector & forces,
                             std::vector<tvm::TaskWithRequirementsPtr> & constraints, double dir)
  { addContactToDynamics(robot, frame, points, forces, constraints, C, dir); };
  // FIXME These points computation are a waste of time if they are not needed
  // FIXME Debug mc_rbdyn::intersection
  // auto s1Points = mc_rbdyn::intersection(s1, s2);
  auto s1Points = s1.points();
  addContactForce(r1.name(), f1, s1Points, data.f1_, data.f1Constraints_, 1.0);
  std::vector<sva::PTransformd> s2Points;
  s2Points.reserve(s1Points.size());
  auto X_b2_b1 =
      r1.mbc().bodyPosW[r1.bodyIndexByName(f1.body())] * r2.mbc().bodyPosW[r2.bodyIndexByName(f2.body())].inv();
  std::transform(s1Points.begin(), s1Points.end(), std::back_inserter(s2Points),
                 [&](const auto & X_b1_p) { return X_b1_p * X_b2_b1; });
  addContactForce(r2.name(), f2, s2Points, data.f2_, data.f2Constraints_, -1.0);
}

auto TVMQPSolver::removeContact(size_t idx) -> ContactIterator
{
  auto & contact = contacts_[idx];
  auto & data = contactsData_[idx];
  const auto & r1 = robot(contact.r1Index());
  auto r1DynamicsIt = dynamics_.find(r1.name());
  if(r1DynamicsIt != dynamics_.end())
  {
    r1DynamicsIt->second->removeFromSolverImpl(*this);
    r1DynamicsIt->second->dynamicFunction().removeContact(r1.frame(contact.r1Surface()->name()));
    r1DynamicsIt->second->addToSolverImpl(*this);
  }
  const auto & r2 = robot(contact.r2Index());
  auto r2DynamicsIt = dynamics_.find(r2.name());
  if(r2DynamicsIt != dynamics_.end())
  {
    r2DynamicsIt->second->removeFromSolverImpl(*this);
    r2DynamicsIt->second->dynamicFunction().removeContact(r2.frame(contact.r2Surface()->name()));
    r2DynamicsIt->second->addToSolverImpl(*this);
  }
  for(const auto & c : data.f1Constraints_) { problem_.remove(*c); }
  for(const auto & c : data.f2Constraints_) { problem_.remove(*c); }
  if(data.contactConstraint_)
  {
    problem_.remove(*data.contactConstraint_);
    data.contactConstraint_.reset();
  }
  contactsData_.erase(contactsData_.begin() + static_cast<decltype(contacts_)::difference_type>(idx));
  return contacts_.erase(contacts_.begin() + static_cast<decltype(contacts_)::difference_type>(idx));
}

} // namespace mc_solver
