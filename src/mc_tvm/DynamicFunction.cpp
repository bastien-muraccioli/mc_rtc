/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_tvm/DynamicFunction.h>

#include <mc_tvm/Robot.h>
#include <mc_tvm/RobotFrame.h>

#include <mc_rtc/logging.h>

namespace mc_tvm
{

DynamicFunction::DynamicFunction(const mc_rbdyn::Robot & robot, bool compensateExternalForces, bool real)
: tvm::function::abstract::LinearFunction(robot.mb().nrDof()), robot_(robot),
  compensateExternalForces_(compensateExternalForces), real_(real), contactTorque_(robot.mb().nrDof()),
  contactOffsetTorque_(Eigen::VectorXd::Zero(robot.mb().nrDof()))
{
  registerUpdates(Update::B, &DynamicFunction::updateb);
  registerUpdates(Update::Jacobian, &DynamicFunction::updateJacobian);
  // b uses the contact offset torque computed with the contact Jacobians
  addInternalDependency<DynamicFunction>(Update::B, Update::Jacobian);
  addOutputDependency<DynamicFunction>(Output::B, Update::B);
  addOutputDependency<DynamicFunction>(Output::Jacobian, Update::Jacobian);
  auto & tvm_robot = robot.tvmRobot();
  if(real_ && !tvm_robot.hasRealRobot())
  {
    mc_rtc::log::error_and_throw(
        "[mc_tvm::DynamicFunction] Requested dynamics on the real robot for {} but it has no real robot set",
        robot_.name());
  }
  if(real_)
  {
    addInputDependency<DynamicFunction>(Update::Jacobian, tvm_robot, Robot::Output::RealH);
    addInputDependency<DynamicFunction>(Update::B, tvm_robot, Robot::Output::RealC);
  }
  else
  {
    addInputDependency<DynamicFunction>(Update::Jacobian, tvm_robot, Robot::Output::H);
    addInputDependency<DynamicFunction>(Update::B, tvm_robot, Robot::Output::C);
  }
  if(compensateExternalForces_)
  {
    addInputDependency<DynamicFunction>(Update::B, tvm_robot, Robot::Output::ExternalForces);
  }
  addVariable(tvm::dot(tvm_robot.q(), 2), true);
  addVariable(tvm_robot.tau(), true);
  jacobian_[tvm_robot.tau().get()] = -Eigen::MatrixXd::Identity(robot_.mb().nrDof(), robot_.mb().nrDof());
  jacobian_[tvm_robot.tau().get()].properties(tvm::internal::MatrixProperties::MINUS_IDENTITY);
  velocity_.setZero();
}

DynamicFunction::ForceContact::ForceContact(const mc_rbdyn::RobotFrame & frame,
                                            std::vector<sva::PTransformd> points,
                                            double dir)
: frame_(frame), points_(std::move(points)), dir_(dir), jac_(frame.tvm_frame().rbdJacobian()),
  blocks_(jac_.compactPath(frame.robot().mb())), force_jac_(6, jac_.dof()), full_jac_(6, frame.robot().mb().nrDof()),
  body_full_jac_(6, frame.robot().mb().nrDof())
{
  for(size_t i = 0; i < points_.size(); ++i) { forces_.add(tvm::Space(3).createVariable("force" + std::to_string(i))); }
  forces_.setZero();
}

void DynamicFunction::ForceContact::updateJacobians(DynamicFunction & parent)
{
  const auto & robot = frame_->robot();
  const auto & bodyJac = jac_.bodyJacobian(robot.mb(), robot.mbc());
  for(int i = 0; i < forces_.numberOfVariables(); ++i)
  {
    const auto & force = forces_[i];
    const auto & point = points_[static_cast<size_t>(i)];
    jac_.translateBodyJacobian(bodyJac, robot.mbc(), point.translation(), force_jac_);
    full_jac_.setZero();
    jac_.addFullJacobian(blocks_, force_jac_, full_jac_);
    parent.jacobian_[force.get()].noalias() = -dir_ * full_jac_.block(3, 0, 3, robot.mb().nrDof()).transpose();
    parent.contactTorque_.noalias() -= parent.jacobian_[force.get()] * force->value();
  }
  if(offset_.vector().squaredNorm() > 0)
  {
    // Offset wrench in the parent body frame at its origin, applied through the body Jacobian (same sign as the
    // force variables: their Jacobian is -dir J^T)
    const sva::ForceVecd offsetBody = frame_->X_b_f().transMul(offset_);
    body_full_jac_.setZero();
    jac_.addFullJacobian(blocks_, bodyJac, body_full_jac_);
    parent.contactOffsetTorque_.noalias() += dir_ * body_full_jac_.transpose() * offsetBody.vector();
  }
}

sva::ForceVecd DynamicFunction::ForceContact::force() const
{
  sva::ForceVecd ret = sva::ForceVecd::Zero();
  for(int i = 0; i < forces_.numberOfVariables(); ++i)
  {
    const auto & force = forces_[i];
    const auto & point = points_[static_cast<size_t>(i)];
    ret += point.transMul(sva::ForceVecd(Eigen::Vector3d::Zero(), force->value()));
  }
  return ret;
}

const tvm::VariableVector & DynamicFunction::addContact(const mc_rbdyn::RobotFrame & frame,
                                                        std::vector<sva::PTransformd> points,
                                                        double dir)
{
  if(frame.robot().name() != robot_.name())
  {
    mc_rtc::log::error_and_throw<std::runtime_error>(
        "Attempted to add a contact for {} to dynamic function belonging to {}", frame.robot().name(), robot_.name());
  }
  auto & fc = contacts_.emplace_back(frame, std::move(points), dir);
  for(const auto & var : fc.forces_) { addVariable(var, true); }
  addInputDependency<DynamicFunction>(Update::Jacobian, frame.tvm_frame(), mc_tvm::RobotFrame::Output::Jacobian);
  return fc.forces_;
}

bool DynamicFunction::contactForceOffset(const mc_rbdyn::RobotFrame & frame, const sva::ForceVecd & offset)
{
  auto it = findContact(frame);
  if(it == contacts_.end()) { return false; }
  it->offset_ = offset;
  return true;
}

sva::ForceVecd DynamicFunction::contactForceOffset(const mc_rbdyn::RobotFrame & frame) const
{
  auto it = findContact(frame);
  if(it == contacts_.end()) { return sva::ForceVecd::Zero(); }
  return it->offset_;
}

void DynamicFunction::removeContact(const mc_rbdyn::RobotFrame & frame)
{
  auto it = findContact(frame);
  if(it != contacts_.end())
  {
    for(const auto & var : it->forces_) { removeVariable(var); }
    contacts_.erase(it);
  }
}

sva::ForceVecd DynamicFunction::contactForce(const mc_rbdyn::RobotFrame & frame) const
{
  auto it = findContact(frame);
  if(it != contacts_.end()) { return (*it).force(); }
  else
  {
    mc_rtc::log::error("No contact at frame {} in dynamic function for {}", frame.name(), robot_.name());
    return sva::ForceVecd(Eigen::Vector6d::Zero());
  }
}

void DynamicFunction::updateb()
{
  b_ = real_ ? robot_.tvmRobot().realC() : robot_.tvmRobot().C();
  if(compensateExternalForces_)
  {
    // External/compensation torques always come from the control robot, regardless of real_
    if(robot_.tvmRobot().tauCompensation()) { b_ -= robot_.tvmRobot().tauCompensation().value(); }
    else
    {
      b_ -= robot_.tvmRobot().tauExternal();
    }
  }
  // H qdd + C - tau_ext - sum J^T (F - F_offset) = tau
  b_ += contactOffsetTorque_;
}

void DynamicFunction::updateJacobian()
{
  const auto & robot = robot_.tvmRobot();
  splitJacobian(real_ ? robot.realH() : robot.H(), robot.alphaD());
  contactTorque_.setZero();
  contactOffsetTorque_.setZero();
  // Contact Jacobians always come from the control robot's kinematics, regardless of real_
  for(auto & c : contacts_) { c.updateJacobians(*this); }
}

auto DynamicFunction::findContact(const mc_rbdyn::RobotFrame & frame) const -> std::vector<ForceContact>::const_iterator
{
  return std::find_if(contacts_.begin(), contacts_.end(), [&](const auto & c) { return c.frame_.get() == &frame; });
}

auto DynamicFunction::findContact(const mc_rbdyn::RobotFrame & frame) -> std::vector<ForceContact>::iterator
{
  return std::find_if(contacts_.begin(), contacts_.end(), [&](const auto & c) { return c.frame_.get() == &frame; });
}

// New method in DynamicFunction or a helper
Eigen::MatrixXd DynamicFunction::stackedContactJacobian()
{
  int nDof = robot_.mb().nrDof();
  int nRows = 0;
  for(const auto & c : contacts_) nRows += 3 * c.forces_.numberOfVariables();

  Eigen::MatrixXd Jc(nRows, nDof);
  int row = 0;
  for(const auto & c : contacts_)
  {
    for(int i = 0; i < c.forces_.numberOfVariables(); ++i)
    {
      // jacobian_[force] is already -dir * J_translated^T
      // recover the 3xnDof block
      Jc.block(row, 0, 3, nDof) = -jacobian_[c.forces_[i].get()].transpose();
      row += 3;
    }
  }
  return Jc; // shape: (3*n_contact_points, nDof)
}

} // namespace mc_tvm
