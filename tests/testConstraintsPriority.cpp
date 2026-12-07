/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_solver/CollisionsConstraint.h>
#include <mc_solver/ConstraintSetLoader.h>
#include <mc_solver/ContactConstraint.h>
#include <mc_solver/DynamicsConstraint.h>
#include <mc_solver/KinematicsConstraint.h>
#include <mc_solver/TVMQPSolver.h>

#include <mc_tasks/MetaTaskLoader.h>
#include <mc_tasks/PostureTask.h>
#include <mc_tasks/TransformTask.h>

#include <tvm/supported_solvers.h>

#include <boost/test/unit_test.hpp>

#include <optional>

#include "utils.h"

namespace
{

const mc_solver::ConstraintStatus * findStatus(const std::vector<mc_solver::ConstraintStatus> & status,
                                               const std::string & name)
{
  auto it = std::find_if(status.begin(), status.end(), [&](const auto & s) { return s.name == name; });
  return it != status.end() ? &(*it) : nullptr;
}

mc_rbdyn::RobotsPtr makeRobots()
{
  [[maybe_unused]] bool configured = configureRobotLoader();
  auto rm = mc_rbdyn::RobotLoader::get_robot_module("JVRC1");
  auto em = mc_rbdyn::RobotLoader::get_robot_module("env/ground");
  return mc_rbdyn::loadRobotAndEnv(*rm, *em);
}

/** Priority level of the task \p task in the problem of \p solver, -1 if absent */
int taskPriority(mc_solver::TVMQPSolver & solver, const tvm::TaskWithRequirements * task)
{
  for(const auto & t : solver.problem().tasks())
  {
    if(t.get() == task) { return t->requirements.priorityLevel().value(); }
  }
  return -1;
}

const std::string joint = "R_KNEE";

} // namespace

BOOST_AUTO_TEST_CASE(TestConstraintPartLoad)
{
  mc_solver::ConstraintPart part;
  BOOST_CHECK(part.isDefault());
  BOOST_CHECK(!part.load(mc_rtc::Configuration{}, "velocity"));
  BOOST_CHECK(part.isDefault());

  auto config = mc_rtc::Configuration::fromYAMLData(R"(
velocity: false
jerk: {priority: 2}
acceleration: {enabled: false, priority: 1}
position: {priority: -1}
)");
  BOOST_REQUIRE(part.load(config, "velocity"));
  BOOST_CHECK(!part.enabled);
  part = {};
  BOOST_REQUIRE(part.load(config, "jerk"));
  BOOST_CHECK(part.enabled);
  BOOST_CHECK_EQUAL(part.priority, 2);
  part = {};
  BOOST_REQUIRE(part.load(config, "acceleration"));
  BOOST_CHECK(!part.enabled);
  BOOST_CHECK_EQUAL(part.priority, 1);
  BOOST_CHECK_THROW(part.load(config, "position"), std::exception);
}

// With the weighted scheme, an inequality part at priority > 0 is a soft constraint, with the weight
// softConstraints().weight
BOOST_AUTO_TEST_CASE(TestWeightedSchemeSoftInequalities)
{
  auto robots = makeRobots();
  mc_solver::TVMQPSolver solver(robots, 0.005);
  BOOST_REQUIRE(solver.scheme() == mc_solver::TVMQPSolver::Scheme::Weighted);
  BOOST_CHECK_EQUAL(solver.softConstraints().weight, 1.0);
  BOOST_CHECK(solver.softConstraints().hardFirst);
  BOOST_CHECK_THROW(solver.softConstraints({0.0, true}), std::exception);
  BOOST_CHECK(solver.softConstraints().slack == mc_solver::TVMQPSolver::SoftConstraintsOptions::Slack::Constraint);
  BOOST_CHECK_THROW(solver.softConstraints(mc_rtc::Configuration::fromYAMLData("{slack: column}")), std::exception);
  solver.softConstraints(mc_rtc::Configuration::fromYAMLData("{weight: 100, hard_first: false, slack: row}"));
  BOOST_CHECK_EQUAL(solver.softConstraints().weight, 100.0);
  BOOST_CHECK(!solver.softConstraints().hardFirst);
  BOOST_CHECK(solver.softConstraints().slack == mc_solver::TVMQPSolver::SoftConstraintsOptions::Slack::Row);

  mc_solver::KinematicsConstraint kinematics(*robots, 0, solver.dt(), {0.1, 0.01, 0.5}, 0.5);
  auto parts = kinematics.parts();
  parts.velocity.priority = 1;
  kinematics.parts(parts);
  solver.addConstraintSet(kinematics);
  bool hasSoftVelocity = false;
  for(const auto & t : solver.problem().tasks())
  {
    if(t->requirements.priorityLevel().value() == 1)
    {
      hasSoftVelocity = true;
      BOOST_CHECK_EQUAL(t->requirements.weight().value(), 100.0);
    }
  }
  BOOST_CHECK(hasSoftVelocity);
  auto soft = std::make_shared<mc_tasks::PostureTask>(solver, 0, 1.0, 1.0);
  solver.addTask(soft);
  BOOST_CHECK(solver.run());
  solver.removeTask(soft);
  solver.removeConstraintSet(kinematics);

  mc_solver::CollisionsConstraint collisions(*robots, 0, 0, solver.dt());
  BOOST_CHECK_THROW(collisions.priority(-1), std::exception);
  collisions.priority(1);
  BOOST_CHECK_EQUAL(collisions.priority(), 1);

  // Contacts are equalities: any priority is fine with the weighted scheme
  mc_solver::ContactConstraint contact(solver.dt(), mc_solver::ContactConstraint::ContactType::Velocity);
  BOOST_CHECK_EQUAL(contact.priority(), 0);
  mc_solver::ContactConstraint softContact(solver.dt(), mc_solver::ContactConstraint::ContactType::Velocity, 10.0);
  BOOST_CHECK_EQUAL(softContact.priority(), 1);
  softContact.priority(2);
  BOOST_CHECK_EQUAL(softContact.priority(), 2);
  BOOST_CHECK_THROW(softContact.priority(-1), std::exception);

  // Tasks
  auto posture = std::make_shared<mc_tasks::PostureTask>(solver, 0, 1.0, 1.0);
  BOOST_CHECK_EQUAL(posture->priority(), 1);
  BOOST_CHECK_THROW(posture->priority(-1), std::exception);
  posture->priority(3);
  BOOST_CHECK_EQUAL(posture->priority(), 3);
}

BOOST_AUTO_TEST_CASE(TestPartsAndPrioritiesFromConfiguration)
{
  auto robots = makeRobots();
  mc_solver::TVMQPSolver solver(robots, 0.005);
  solver.scheme("hierarchical");
  BOOST_CHECK_THROW(solver.scheme("lexicographic"), std::exception);

  auto config = mc_rtc::Configuration::fromYAMLData(R"(
type: kinematics
damper: [0.1, 0.01, 0.5]
velocity: {priority: 1}
acceleration: false
jerk: false
)");
  auto kinematics = mc_solver::ConstraintSetLoader::load<mc_solver::KinematicsConstraint>(solver, config);
  BOOST_CHECK_EQUAL(kinematics->parts().velocity.priority, 1);
  BOOST_CHECK(!kinematics->parts().acceleration.enabled);
  BOOST_CHECK(!kinematics->parts().jerk.enabled);
  solver.addConstraintSet(*kinematics);

  auto postureConfig = mc_rtc::Configuration::fromYAMLData(R"(
type: posture
stiffness: 1.0
weight: 10.0
priority: 2
)");
  auto posture = mc_tasks::MetaTaskLoader::load<mc_tasks::PostureTask>(solver, postureConfig);
  BOOST_CHECK_EQUAL(posture->priority(), 2);
  solver.addTask(posture);

  solver.monitorConstraints(true, false);
  BOOST_REQUIRE(solver.run());
  const auto prefix = "kinematics_" + robots->robot().name();
  const auto status = solver.constraintsStatus();
  const auto * position = findStatus(status, prefix + "/position");
  const auto * velocity = findStatus(status, prefix + "/velocity");
  BOOST_REQUIRE(position && velocity);
  BOOST_CHECK_EQUAL(position->priority, 0);
  BOOST_CHECK_EQUAL(velocity->priority, 1);
  // Disabled parts are not in the problem
  BOOST_CHECK(findStatus(status, prefix + "/acceleration") == nullptr);
  BOOST_CHECK(findStatus(status, prefix + "/jerk") == nullptr);
}

#ifdef TVM_USE_LEXLS

// A task of a higher priority is solved exactly whatever the weight of the lower priority tasks
BOOST_AUTO_TEST_CASE(TestHierarchicalTaskPriority)
{
  // Joint acceleration of the knee with two posture tasks with different targets
  auto kneeAcceleration = [](mc_solver::TVMQPSolver::Scheme scheme, bool withSecond, int secondPriority)
  {
    auto robots = makeRobots();
    mc_solver::TVMQPSolver solver(robots, 0.005);
    solver.scheme(scheme);
    const auto & robot = robots->robot();
    const auto jIdx = robot.jointIndexByName(joint);
    const double q0 = robot.mbc().q[jIdx][0];
    auto first = std::make_shared<mc_tasks::PostureTask>(solver, 0, 10.0, 1.0);
    first->target({{joint, {q0 + 0.1}}});
    solver.addTask(first);
    std::shared_ptr<mc_tasks::PostureTask> second;
    if(withSecond)
    {
      second = std::make_shared<mc_tasks::PostureTask>(solver, 0, 10.0, 1000.0);
      second->target({{joint, {q0 - 0.1}}});
      second->priority(secondPriority);
      solver.addTask(second);
      BOOST_CHECK_EQUAL(taskPriority(solver, solver.problem().tasks().back().get()), secondPriority);
    }
    BOOST_REQUIRE(solver.run());
    return robot.mbc().alphaD[jIdx][0];
  };
  using Scheme = mc_solver::TVMQPSolver::Scheme;
  const double alone = kneeAcceleration(Scheme::Hierarchical, false, 1);
  BOOST_CHECK(alone > 0);
  // Hierarchical: the second task, at a lower priority, does not change the solution of the first one
  BOOST_CHECK_SMALL(kneeAcceleration(Scheme::Hierarchical, true, 2) - alone, 1e-6);
  // Same level: the heavier second task wins
  BOOST_CHECK(kneeAcceleration(Scheme::Hierarchical, true, 1) < 0);
  // Weighted scheme: the levels are approximated with weights, the second task changes the solution
  BOOST_CHECK(std::abs(kneeAcceleration(Scheme::Weighted, true, 2) - alone) > 1e-3);
}

// An inequality part at a priority > 0 is still satisfied by the tasks of the lower levels
BOOST_AUTO_TEST_CASE(TestHierarchicalInequalityPriority)
{
  auto robots = makeRobots();
  mc_solver::TVMQPSolver solver(robots, 0.005);
  solver.scheme(mc_solver::TVMQPSolver::Scheme::Hierarchical);
  const auto & robot = robots->robot();

  mc_solver::KinematicsConstraint kinematics(*robots, 0, solver.dt(), {0.1, 0.01, 0.5}, 0.5);
  auto parts = kinematics.parts();
  parts.position.priority = 1;
  parts.velocity.priority = 1;
  kinematics.parts(parts);
  solver.addConstraintSet(kinematics);

  const auto jIdx = robot.jointIndexByName(joint);
  const double qu = robot.qu()[jIdx][0];
  auto posture = std::make_shared<mc_tasks::PostureTask>(solver, 0, 10.0, 1.0);
  posture->target({{joint, {qu + 0.5}}});
  posture->priority(2);
  solver.addTask(posture);
  auto frameTask = std::make_shared<mc_tasks::TransformTask>(robot.frame("WAIST_R_S"), 1.0, 1.0);
  frameTask->priority(2);
  solver.addTask(frameTask);

  solver.monitorConstraints(true, false);
  auto & mutRobot = robots->robot();
  mutRobot.mbc().q[jIdx][0] = qu - 0.001 * (qu - robot.ql()[jIdx][0]);
  mutRobot.mbc().alpha[jIdx][0] = 0.0;
  mutRobot.forwardKinematics();
  mutRobot.forwardVelocity();
  BOOST_REQUIRE(solver.run());
  const auto status = solver.constraintsStatus();
  const auto * position = findStatus(status, "kinematics_" + robot.name() + "/position");
  BOOST_REQUIRE(position);
  BOOST_CHECK_EQUAL(position->priority, 1);
  BOOST_CHECK(position->activeRows().find(joint + " (upper)") != std::string::npos);
  BOOST_CHECK(position->maxViolation < 1e-6);

  // Tasks added and removed between two solves
  solver.removeTask(frameTask);
  BOOST_REQUIRE(solver.run());
  solver.addTask(frameTask);
  BOOST_REQUIRE(solver.run());
}

#endif

#ifdef TVM_USE_PROXQP

#  include <mc_tvm/Robot.h>

#  include <tvm/function/BasicLinearFunction.h>
#  include <tvm/task_dynamics/None.h>

namespace
{

/** Knee acceleration of a posture task under the kinematics constraint, solved by the weighted scheme with the given
 * QP solver. With \p infeasible, the knee acceleration is also constrained to be >= 1 and <= -1. Returns nullopt if
 * the solve fails */
std::optional<double> weightedKneeAcceleration(mc_solver::TVMQPSolver::WeightedSolver qp,
                                               bool elastic,
                                               bool infeasible,
                                               bool * relaxed = nullptr,
                                               int infeasiblePriority = 0,
                                               bool hardFirst = true)
{
  auto robots = makeRobots();
  mc_solver::TVMQPSolver solver(robots, 0.005);
  solver.weightedSolver(qp);
  solver.softConstraints({1e4, hardFirst});
  auto options = solver.proxqpOptions();
  options.elastic = elastic;
  solver.proxqpOptions(options);
  const auto & robot = robots->robot();
  mc_solver::KinematicsConstraint kinematics(*robots, 0, solver.dt(), {0.1, 0.01, 0.5}, 0.5);
  solver.addConstraintSet(kinematics);
  const auto jIdx = robot.jointIndexByName(joint);
  auto posture = std::make_shared<mc_tasks::PostureTask>(solver, 0, 10.0, 1.0);
  posture->target({{joint, {robot.mbc().q[jIdx][0] + 0.1}}});
  solver.addTask(posture);
  if(infeasible)
  {
    // Two rows on the knee acceleration: alphaD >= 1 and alphaD <= -1
    const auto & alphaD = robot.tvmRobot().alphaD();
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(2, alphaD->size());
    A.col(robot.mb().jointPosInDof(static_cast<int>(jIdx))).setOnes();
    auto f = std::make_shared<tvm::function::BasicLinearFunction>(A, alphaD);
    solver.problem().add(
        Eigen::Vector2d(1, -tvm::constant::big_number) <= f <= Eigen::Vector2d(tvm::constant::big_number, -1),
        tvm::task_dynamics::None(), solver.constraintRequirements("infeasible", infeasiblePriority, true));
  }
  bool ok = solver.run();
  if(relaxed) { *relaxed = solver.relaxed(); }
  if(!ok) { return std::nullopt; }
  return robot.mbc().alphaD[jIdx][0];
}

} // namespace

BOOST_AUTO_TEST_CASE(TestProxQPWeightedSolver)
{
  using QP = mc_solver::TVMQPSolver::WeightedSolver;
  bool relaxed = true;

  // Feasible problem: ProxQP, with or without the elastic mode, gives the solution of the default solver
  auto reference = weightedKneeAcceleration(QP::Default, false, false);
  BOOST_REQUIRE(reference);
  BOOST_CHECK(*reference > 0);
  auto proxqp = weightedKneeAcceleration(QP::ProxQP, false, false, &relaxed);
  BOOST_REQUIRE(proxqp);
  BOOST_CHECK(!relaxed);
  BOOST_CHECK_SMALL(*proxqp - *reference, 1e-4 * std::max(1.0, std::abs(*reference)));
  auto elastic = weightedKneeAcceleration(QP::ProxQP, true, false, &relaxed);
  BOOST_REQUIRE(elastic);
  BOOST_CHECK(!relaxed);
  BOOST_CHECK_SMALL(*elastic - *reference, 1e-4 * std::max(1.0, std::abs(*reference)));

  // Infeasible problem: only the elastic mode succeeds, with the solution of the closest feasible problem (both
  // rows shifted by 1, alphaD = 0)
  BOOST_CHECK(!weightedKneeAcceleration(QP::Default, false, true));
  BOOST_CHECK(!weightedKneeAcceleration(QP::ProxQP, false, true));
  auto relaxedSolution = weightedKneeAcceleration(QP::ProxQP, true, true, &relaxed);
  BOOST_REQUIRE(relaxedSolution);
  BOOST_CHECK(relaxed);
  BOOST_CHECK_SMALL(*relaxedSolution, 1e-3);
}

// The same infeasible rows at priority 1 are soft constraints: every solver succeeds, the violation is shared between
// both rows (alphaD ~ 0, the posture task has a much lower weight than softConstraintsWeight)
BOOST_AUTO_TEST_CASE(TestWeightedSchemeInfeasibleSoftInequalities)
{
  using QP = mc_solver::TVMQPSolver::WeightedSolver;
  // Hard first (default): the hard version fails, the soft one is solved and the solution is flagged as relaxed
  bool relaxed = false;
  auto soft = weightedKneeAcceleration(QP::Default, false, true, &relaxed, 1);
  BOOST_REQUIRE(soft);
  BOOST_CHECK(relaxed);
  BOOST_CHECK_SMALL(*soft, 1e-2);
  // Always soft: same solution, in one solve
  auto alwaysSoft = weightedKneeAcceleration(QP::Default, false, true, &relaxed, 1, false);
  BOOST_REQUIRE(alwaysSoft);
  BOOST_CHECK(!relaxed);
  BOOST_CHECK_SMALL(*alwaysSoft - *soft, 1e-6);
  auto proxqp = weightedKneeAcceleration(QP::ProxQP, false, true, &relaxed, 1);
  BOOST_REQUIRE(proxqp);
  BOOST_CHECK(relaxed);
  BOOST_CHECK_SMALL(*proxqp - *soft, 1e-4);
  // Feasible problem: the hard version succeeds
  auto feasible = weightedKneeAcceleration(QP::Default, false, false, &relaxed, 1);
  BOOST_REQUIRE(feasible);
  BOOST_CHECK(!relaxed);
}

BOOST_AUTO_TEST_CASE(TestProxQPOptionsFromConfiguration)
{
  auto robots = makeRobots();
  mc_solver::TVMQPSolver solver(robots, 0.005);
  mc_rtc::Configuration config;
  config.add("elastic", true);
  config.add("eps_abs", 1e-8);
  config.add("max_iter", 50);
  solver.proxqpOptions(config);
  BOOST_CHECK(solver.proxqpOptions().elastic);
  BOOST_CHECK_EQUAL(solver.proxqpOptions().epsAbs, 1e-8);
  BOOST_CHECK_EQUAL(solver.proxqpOptions().maxIter, 50);
  BOOST_CHECK(solver.proxqpOptions().warmStart);
  solver.weightedSolver("proxqp");
  BOOST_CHECK(solver.weightedSolver() == mc_solver::TVMQPSolver::WeightedSolver::ProxQP);
  BOOST_CHECK_THROW(solver.weightedSolver("unknown"), std::runtime_error);
  BOOST_CHECK(solver.weightedSolver() == mc_solver::TVMQPSolver::WeightedSolver::ProxQP);
  mc_rtc::Configuration bad;
  bad.add("max_iter", 0);
  BOOST_CHECK_THROW(solver.proxqpOptions(bad), std::runtime_error);
}

#endif
