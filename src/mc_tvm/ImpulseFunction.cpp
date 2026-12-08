/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_tvm/ImpulseFunction.h>
#include <mc_tvm/RobotFrame.h>
#include <numeric>

namespace mc_tvm
{

ImpulseFunction::ImpulseFunction(const mc_rbdyn::Robot & robot, const mc_rbdyn::RobotFrame & frame, const Eigen::Vector3d normal, double lambda_high, double lambda_low, double c_res, double delta_t, double limit_multiplier, Eigen::VectorXd limit_high, Eigen::VectorXd limit_low, bool enforce_high_limit)
: tvm::function::abstract::LinearFunction(robot.mb().nrDof()), robot_(robot), frame_(frame), normal_(normal), lambda_high(lambda_high), lambda_low(lambda_low), c_res_(c_res), delta_t_(delta_t), limit_multiplier_(limit_multiplier), limit_high_(limit_high), limit_low_(limit_low), enforce_high_limit_(enforce_high_limit)
  , jac_(frame.tvm_frame().rbdJacobian()), coriolis_calculator_(rbd::Coriolis(robot_.mb()))
{
  assert(frame_->robot().robotIndex() == robot_.robotIndex() && "ImpulseFunction frame must belong to the robot");
  auto & tvm_robot = robot.tvmRobot();
  registerUpdates(Update::B, &ImpulseFunction::updateb);
  registerUpdates(Update::Jacobian, &ImpulseFunction::updateJacobian);
  addOutputDependency<ImpulseFunction>(Output::B, Update::B);
  addInputDependency<ImpulseFunction>(Update::B, *this, Output::Jacobian);
  addOutputDependency<ImpulseFunction>(Output::Jacobian, Update::Jacobian);
  addInputDependency<ImpulseFunction>(Update::Jacobian, tvm_robot, Robot::Output::H);
  addInputDependency<ImpulseFunction>(Update::Jacobian, tvm_robot, Robot::Output::C);
  addInputDependency<ImpulseFunction>(Update::B, tvm_robot, Robot::Output::H); // TODO check if needed
  addVariable(tvm_robot.alphaD(), true);

  startParam = tvm_robot.qFloatingBase() ? tvm_robot.qFloatingBase()->space().tSize() : 0;

  pre_multiplier_ = Eigen::MatrixXd::Identity(robot.mb().nrDof(), robot.mb().nrDof());
  if(startParam > 0)
  {
    pre_multiplier_.block(0, 0, startParam, startParam).setZero();
  }
  b_ = Eigen::VectorXd::Zero(robot.mb().nrDof());

  tau_imp_pred = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  tau_imp_act = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  tau_imp_deriv = Eigen::VectorXd::Zero(robot_.mb().nrDof());

  last_joint_velocities_ = Eigen::VectorXd::Zero(robot_.mb().nrDof());

  q_d = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  q_d_filter_.reset(Eigen::VectorXd::Zero(robot_.mb().nrDof()));
  num_qd = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  num_qdd = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  lambda = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  margin_up_ = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  margin_low_ = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  high_lambda_latch_ = std::vector<bool>(robot_.mb().nrDof(), false);
  high_lambda_latch_count_ = Eigen::VectorXi::Zero(robot_.mb().nrDof());
  M_previous = robot_.tvmRobot().H();
  jac_p =Eigen::MatrixXd::Zero(3,robot_.mb().nrDof());
  constraint_right_side_ = Eigen::VectorXd::Zero(robot_.mb().nrDof());
}

ImpulseFunction::ImpulseFunction(const std::shared_ptr<mc_tasks::BSplineTrajectoryTask> & BSplineVel, const mc_rbdyn::Robot & robot, const mc_rbdyn::RobotFrame & frame, const Eigen::Vector3d normal, double lambda_high, double lambda_low, double c_res, double delta_t, double limit_multiplier, Eigen::VectorXd limit_high, Eigen::VectorXd limit_low, bool enforce_high_limit, double tau_high, double K, double * Activation_height)
: tvm::function::abstract::LinearFunction(robot.mb().nrDof()),
  BSplineVel_(BSplineVel),
  robot_(robot),
  frame_(frame),
  normal_(normal),
  lambda_high(lambda_high),
  lambda_low(lambda_low),
  c_res_(c_res),
  delta_t_(delta_t),
  limit_multiplier_(limit_multiplier),
  limit_high_(limit_high),
  limit_low_(limit_low),
  enforce_high_limit_(enforce_high_limit),
  Activation_height_(Activation_height),
  K_(K),
  tau_high_(tau_high),
  jac_(frame.tvm_frame().rbdJacobian()),
  coriolis_calculator_(rbd::Coriolis(robot_.mb()))
{
  assert(frame_->robot().robotIndex() == robot_.robotIndex() && "ImpulseFunction frame must belong to the robot");
  auto & tvm_robot = robot.tvmRobot();
  registerUpdates(Update::B, &ImpulseFunction::updateb);
  registerUpdates(Update::Jacobian, &ImpulseFunction::updateJacobian);
  addOutputDependency<ImpulseFunction>(Output::B, Update::B);
  addInputDependency<ImpulseFunction>(Update::B, *this, Output::Jacobian);
  addOutputDependency<ImpulseFunction>(Output::Jacobian, Update::Jacobian);
  addInputDependency<ImpulseFunction>(Update::Jacobian, tvm_robot, Robot::Output::H);
  addInputDependency<ImpulseFunction>(Update::Jacobian, tvm_robot, Robot::Output::C);
  addInputDependency<ImpulseFunction>(Update::B, tvm_robot, Robot::Output::H); // TODO check if needed
  addVariable(tvm_robot.alphaD(), true);

  linear_constraint_flag=true;

  startParam = tvm_robot.qFloatingBase() ? tvm_robot.qFloatingBase()->space().tSize() : 0;

  pre_multiplier_ = Eigen::MatrixXd::Identity(robot.mb().nrDof(), robot.mb().nrDof());
  if(startParam > 0)
  {
    pre_multiplier_.block(0, 0, startParam, startParam).setZero();
  }
  // pre_multiplier_(30, 30) = 0;
  // pre_multiplier_(31, 31) = 0;
  // pre_multiplier_(29, 29) = 0;

  b_ = Eigen::VectorXd::Zero(robot.mb().nrDof());

  tau_imp_pred = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  tau_imp_act = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  tau_imp_deriv = Eigen::VectorXd::Zero(robot_.mb().nrDof());

  last_joint_velocities_ = Eigen::VectorXd::Zero(robot_.mb().nrDof());

  q_d = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  q_d_filter_.reset(Eigen::VectorXd::Zero(robot_.mb().nrDof()));
  num_qd = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  num_qdd = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  lambda = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  margin_up_ = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  margin_low_ = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  high_lambda_latch_ = std::vector<bool>(robot_.mb().nrDof(), false);
  high_lambda_latch_count_ = Eigen::VectorXi::Zero(robot_.mb().nrDof());
  M_previous = robot_.tvmRobot().H();
  jac_p =Eigen::MatrixXd::Zero(3,robot_.mb().nrDof());
  constraint_right_side_ = Eigen::VectorXd::Zero(robot_.mb().nrDof());
  mc_rtc::log::info("Distance between the hammer tip and the nail before impact: {}", *Activation_height_);
  mc_rtc::log::info("Distance when the higher torque limit will be equal to tu or tl: {}", *Activation_height_ * K_);
}

void ImpulseFunction::updateb() // TODO possibly make this function dependent on updateJacobian and use the jacobians etc in class variables rather than local function variables
{
  // mc_rtc::log::info("Landed in the updateb of ImpulseFunction");
  const auto & robot = robot_.tvmRobot();
  auto M = robot.H();
  
  // Check the mass matrix before inversion (for better debugging)
  assert(M.rows() == robot_.mb().nrDof());
  assert(M.cols() == robot_.mb().nrDof());
  assert(std::abs(M.determinant()) > 1e-5 && "Mass matrix is singular");


  // Get jacobian of the robot frame
  const rbd::MultiBody robot_mb = robot_.mb();
  const rbd::MultiBodyConfig mbc = robot_.mbc();
  const auto & world_frame_jacobian = jac_.jacobian(robot_mb, mbc);
  Eigen::MatrixXd full_world_frame_jacobian(6, robot_.mb().nrDof());
  jac_.fullJacobian(robot_mb, world_frame_jacobian, full_world_frame_jacobian);

  const auto & world_frame_jacobian_dot = jac_.jacobianDot(robot_mb, mbc);
  Eigen::MatrixXd full_world_frame_jacobian_dot(6, robot_.mb().nrDof());
  jac_.fullJacobian(robot_mb, world_frame_jacobian_dot, full_world_frame_jacobian_dot);
  P_n = normal_ * normal_.transpose();

  assert(full_world_frame_jacobian.cols() == robot_.mb().nrDof());

  Eigen::MatrixXd linear_jacobian = full_world_frame_jacobian.bottomRows(3);
  Eigen::MatrixXd linear_jacobiand = full_world_frame_jacobian_dot.bottomRows(3);

  Eigen::MatrixXd C = coriolis_calculator_.coriolis(robot_.mb(), robot_.mbc());
  Eigen::MatrixXd Mi = M.inverse();
  Eigen::MatrixXd M_d_ = C + C.transpose();

  const double me = 1/(normal_.transpose() * linear_jacobian * Mi * linear_jacobian.transpose() * normal_);
  double me_d = -1.f * static_cast<double>(normal_.transpose() * (linear_jacobiand * Mi * linear_jacobian.transpose() -
    linear_jacobian * Mi * M_d_ * Mi * linear_jacobian.transpose() +
    linear_jacobian * Mi * linear_jacobiand.transpose()) * normal_) * me * me;
  me_previous=me;
  Eigen::MatrixXd J_dq_new = -((c_res_+1)/delta_t_) * (linear_jacobiand.transpose() * me * P_n * linear_jacobian +
    linear_jacobian.transpose() * me_d * P_n * linear_jacobian +
    linear_jacobian.transpose() * me * P_n * linear_jacobiand);

  q_d_filter_.update(tvm::dot(robot.q(), 1)->value());
  q_d = q_d_filter_.eval();
 
  // These are now used as constants but if used in a final version should be taken in initialization from input parameters
  double timestep = 0.005;

  // Populate joint velocities generically from encoder velocities
  num_qd.setZero();
  const auto & current_vel = robot_.encoderVelocities();
  for(size_t i = 0; i < current_vel.size(); ++i)
  {
    const auto & jname = robot_.refJointOrder()[i];
    if(robot_.hasJoint(jname))
    {
      auto jIndex = robot_.jointIndexByName(jname);
      int dofIndex = robot_.mb().jointPosInDof(static_cast<int>(jIndex));
      if(dofIndex >= 0 && dofIndex < num_qd.size())
      {
        num_qd(dofIndex) = current_vel[i];
      }
    }
  }

  b_ = pre_multiplier_ * J_dq_new * q_d;
  // b_ = pre_multiplier_ * J_dq_new * num_qd;

  if(linear_constraint_flag){
    Eigen::Vector3d diff_pos = robot_.frame("Hammer_head").position().translation() - BSplineVel_->target().translation();
    double current_pos = diff_pos.norm();
    if(*Activation_height_ * K_ < current_pos && current_pos < *Activation_height_){
      Eigen::Vector3d hammer_linear_vel = linear_jacobian_ * q_d;
      double d_dot = (current_pos > 1e-6) ? (diff_pos.dot(hammer_linear_vel) / current_pos) : 0.0;
      double d_limit_rate = (1.0 - tau_high_) / (*Activation_height_ - *Activation_height_ * K_) * d_dot;
      if(enforce_high_limit_){
        b_ -= pre_multiplier_ * robot_.tvmRobot().limits().tu * d_limit_rate;
      }
      else{
        b_ -= pre_multiplier_ * robot_.tvmRobot().limits().tl * d_limit_rate;
      }
    }
  }
  // Take the numerical derivative of the joint velocities
  for (int i = 0; i < robot_.mb().nrDof(); ++i)
  {
    double current_speed = num_qd(i);
    double past_speed = last_joint_velocities_(i);
    num_qdd(i) = (current_speed - past_speed) / timestep;
  }
  
  tau_imp_pred=-1.f * (1+c_res_)/delta_t_ * linear_jacobian_.transpose()*me_*P_n*linear_jacobian_*q_d;
  last_joint_velocities_ = num_qd;

  // now add the limits termwise, lambda*sng(tau_I_max - tau_I)*sqrt(tau_I_max - tau_I)
  assert(b_.size() == robot_.mb().nrDof());
  assert(limit_high_.size() == robot_.mb().nrDof());
  assert(limit_low_.size() == robot_.mb().nrDof());
  assert(tau_imp_pred.size() == robot_.mb().nrDof());
  getLambda();

  if(enforce_high_limit_)
  {
    for (int i = startParam; i < b_.size(); ++i)
    {
      b_(i) -= lambda(i) * margin_up_(i);
      constraint_right_side_(i) = lambda(i) * margin_up_(i);
    }
  } else
  {
    for (int i = startParam; i < b_.size(); ++i)
    {
      b_(i) -= lambda(i) * margin_low_(i);
      constraint_right_side_(i) = lambda(i) * margin_low_(i);
    }
  }


}

void ImpulseFunction::updateJacobian()
{
  const auto & robot = robot_.tvmRobot();
  auto M = robot.H();

  assert(M.rows() == robot_.mb().nrDof());
  assert(M.cols() == robot_.mb().nrDof());
  assert(std::abs(M.determinant()) > 1e-5 && "Mass matrix is singular");

  const rbd::MultiBody robot_mb = robot_.mb();
  const rbd::MultiBodyConfig mbc = robot_.mbc();
  
  const auto & world_frame_jacobian = jac_.jacobian(robot_mb, mbc);
  Eigen::MatrixXd full_world_frame_jacobian(6, robot_.mb().nrDof());
  jac_.fullJacobian(robot_mb, world_frame_jacobian, full_world_frame_jacobian);
  
  const auto & world_frame_jacobian_dot = jac_.jacobianDot(robot_mb, mbc);
  Eigen::MatrixXd full_world_frame_jacobian_dot(6, robot_.mb().nrDof());
  jac_.fullJacobian(robot_mb, world_frame_jacobian_dot, full_world_frame_jacobian_dot);

  P_n = normal_ * normal_.transpose();
  linear_jacobian_ = full_world_frame_jacobian.bottomRows(3);
  linear_jacobiand_ = full_world_frame_jacobian_dot.bottomRows(3);

  Mi_ = M.inverse();
  me_ = 1 / (normal_.transpose() * linear_jacobian_ * Mi_ * linear_jacobian_.transpose() * normal_);
  
  Eigen::MatrixXd C = coriolis_calculator_.coriolis(robot_mb, mbc);
  Eigen::MatrixXd M_d_ = C + C.transpose();
  
  me_d_ = -1.f * static_cast<double>(normal_.transpose() * (linear_jacobiand_ * Mi_ * linear_jacobian_.transpose() -
    linear_jacobian_ * Mi_ * M_d_ * Mi_ * linear_jacobian_.transpose() +
    linear_jacobian_ * Mi_ * linear_jacobiand_.transpose()) * normal_) * me_ * me_;

  J_ddq = -1.f * ((c_res_+1.f)/(delta_t_)) * pre_multiplier_ * linear_jacobian_.transpose() * me_ * P_n * linear_jacobian_;

  splitJacobian(J_ddq, robot.alphaD());
}

void ImpulseFunction::getLambda()
{
  if(linear_constraint_flag){
    double current_pos = (robot_.frame("Hammer_head").position().translation() - BSplineVel_->target().translation()).norm();
    if(current_pos < *Activation_height_){
      double travelled_distance = *Activation_height_ - current_pos;
      limit_high_ = limit_multiplier_ * (robot_.tvmRobot().limits().tu * (1 - tau_high_) / (*Activation_height_ - *Activation_height_* K_) * travelled_distance + robot_.tvmRobot().limits().tu*tau_high_);
      limit_low_ = limit_multiplier_ * (robot_.tvmRobot().limits().tl * (1 - tau_high_)/ (*Activation_height_ - *Activation_height_* K_) * travelled_distance + robot_.tvmRobot().limits().tl*tau_high_);
    }
    if (current_pos < *Activation_height_ * K_){
      limit_high_ = limit_multiplier_ * robot_.tvmRobot().limits().tu;
      limit_low_ = limit_multiplier_ * robot_.tvmRobot().limits().tl;
    }
  }
  margin_up_ = limit_high_ - tau_imp_pred;
  margin_low_ = limit_low_ - tau_imp_pred;
  for (int i = startParam; i < robot_.mb().nrDof(); ++i)
  {
    if(margin_up_(i) < 0 || margin_low_(i) > 0)
      lambda(i)=lambda_high;
    else 
      lambda(i)=lambda_low;
  }
}



Eigen::VectorXd & ImpulseFunction::JointAcc()
{
  alpha_d = robot_.tvmRobot().alphaD()->value();
  return alpha_d;
}




Eigen::VectorXd & ImpulseFunction::JointAccNum()
{
  return num_qdd;
}

Eigen::VectorXd & ImpulseFunction::JointVelNum()
{
  return num_qd;
}

} // namespace mc_tvm

