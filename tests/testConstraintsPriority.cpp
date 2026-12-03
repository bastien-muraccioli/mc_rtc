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

// With the weighted scheme, only the equalities can be at levels > 0: an inequality part at priority > 0 is rejected
// before the problem is changed
BOOST_AUTO_TEST_CASE(TestWeightedSchemeRejectsInequalityPriority)
{
  auto robots = makeRobots();
  mc_solver::TVMQPSolver solver(robots, 0.005);
  BOOST_REQUIRE(solver.scheme() == mc_solver::TVMQPSolver::Scheme::Weighted);

  mc_solver::KinematicsConstraint kinematics(*robots, 0, solver.dt(), {0.1, 0.01, 0.5}, 0.5);
  auto parts = kinematics.parts();
  parts.velocity.priority = 1;
  kinematics.parts(parts);
  BOOST_CHECK_THROW(solver.addConstraintSet(kinematics), std::exception);
  BOOST_CHECK(solver.problem().tasks().empty());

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
