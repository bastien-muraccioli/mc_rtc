/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_solver/KinematicsConstraint.h>
#include <mc_solver/TVMQPSolver.h>

#include <mc_tasks/PostureTask.h>
#include <mc_tasks/TransformTask.h>

#include <mc_tvm/Robot.h>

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

} // namespace

BOOST_AUTO_TEST_CASE(TestConstraintsMonitoring)
{
  [[maybe_unused]] bool configured = configureRobotLoader();
  auto rm = mc_rbdyn::RobotLoader::get_robot_module("JVRC1");
  auto em = mc_rbdyn::RobotLoader::get_robot_module("env/ground");
  auto robots = mc_rbdyn::loadRobotAndEnv(*rm, *em);
  mc_solver::TVMQPSolver solver(robots, 0.005);
  const auto & robot = robots->robot();

  mc_solver::KinematicsConstraint kinematics(*robots, 0, solver.dt(), {0.1, 0.01, 0.5}, 0.5);
  solver.addConstraintSet(kinematics);

  // Drive a joint beyond its upper position limit: the position limit (velocity damper) has to stop it
  const std::string joint = "R_KNEE";
  const auto jIdx = robot.jointIndexByName(joint);
  const double qu = robot.qu()[jIdx][0];
  auto posture = std::make_shared<mc_tasks::PostureTask>(solver, 0, 10.0, 1.0);
  posture->target({{joint, {qu + 0.5}}});
  solver.addTask(posture);
  // A task using the robot kinematics, as in any controller: the robot kinematics update also synchronizes the tvm
  // variables (q, dq) read by the joint limits with the robot state
  auto frameTask = std::make_shared<mc_tasks::TransformTask>(robot.frame("WAIST_R_S"), 1.0, 1.0);
  solver.addTask(frameTask);

  // Disabled by default: nothing is computed
  BOOST_REQUIRE(!solver.monitoringConstraints());
  BOOST_REQUIRE(solver.run());
  BOOST_REQUIRE(solver.constraintsStatus().empty());

  // Enabled (no logger nor GUI attached: only the status is computed)
  solver.monitorConstraints(true, false);
  BOOST_REQUIRE(solver.monitoringConstraints());
  // Start inside the safety distance of the upper limit (ds = 0.01 * range) at rest: the damper requires the joint to
  // move away from the limit while the posture task pulls it toward the limit, the upper bound row is active
  auto & mutRobot = robots->robot();
  mutRobot.mbc().q[jIdx][0] = qu - 0.001 * (qu - robot.ql()[jIdx][0]);
  mutRobot.mbc().alpha[jIdx][0] = 0.0;
  mutRobot.forwardKinematics();
  mutRobot.forwardVelocity();
  BOOST_REQUIRE(solver.run());
  auto status = solver.constraintsStatus();
  const auto prefix = "kinematics_" + robot.name();
  for(const auto & part : {"/position", "/velocity", "/acceleration", "/jerk"})
  {
    BOOST_REQUIRE_MESSAGE(findStatus(status, prefix + part), "Missing " << prefix + part);
  }
  const auto * position = findStatus(status, prefix + "/position");
  const auto dofs = mc_solver::TVMQPSolver::dofNames(robot, false);
  BOOST_REQUIRE(position->rows == dofs);
  BOOST_REQUIRE_EQUAL(position->active.size(), static_cast<Eigen::Index>(dofs.size()));
  const auto row = static_cast<Eigen::Index>(std::distance(dofs.begin(), std::find(dofs.begin(), dofs.end(), joint)));
  BOOST_REQUIRE(row < position->active.size());
  BOOST_CHECK_EQUAL(position->active(row), 1.0);
  BOOST_CHECK(position->nActive >= 1);
  BOOST_CHECK(position->activeRows().find(joint + " (upper)") != std::string::npos);
  BOOST_CHECK(position->maxViolation < 1e-6);

  // The entries are dropped once the constraints leave the problem
  solver.removeConstraintSet(kinematics);
  BOOST_REQUIRE(solver.run());
  BOOST_CHECK(findStatus(solver.constraintsStatus(), prefix + "/position") == nullptr);

  // Disabled again: nothing is computed
  solver.monitorConstraints(false, false);
  BOOST_CHECK(solver.constraintsStatus().empty());
}
