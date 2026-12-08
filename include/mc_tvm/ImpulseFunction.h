/*
* Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tasks/BSplineTrajectoryTask.h>

#include <mc_tvm/api.h>

#include <mc_rbdyn/fwd.h>

#include <tvm/function/abstract/LinearFunction.h>

#include <RBDyn/Jacobian.h>

#include <RBDyn/Coriolis.h>

#include <SpaceVecAlg/SpaceVecAlg>

#include <mc_tvm/Robot.h>
#include <mc_filter/LowPass.h>

namespace mc_tvm
{

/** Implement the equation of motion for a given robot.
 *
 * It can be given contacts that will be integrated into the equation of
 * motion (\see ImpulseFunction::addContact).
 *
 * It manages the force variables related to these contacts.
 *
 * Notably, it does not take care of enforcing Newton 3rd law of motion when
 * two actuated robots are in contact.
 *
 */
struct MC_TVM_DLLAPI ImpulseFunction : public tvm::function::abstract::LinearFunction
{
public:
  using Output = tvm::function::abstract::LinearFunction::Output;
  DISABLE_OUTPUTS(Output::JDot)
  SET_UPDATES(ImpulseFunction, Jacobian, B)

  /** Construct the equation of motion for a given robot */
  ImpulseFunction(const mc_rbdyn::Robot & robot, const mc_rbdyn::RobotFrame & frame, const Eigen::Vector3d normal , double lambda_high, double lambda_low, double c_res, double delta_t, double limit_multiplier, Eigen::VectorXd limit_high, Eigen::VectorXd limit_low, bool enforce_high_limit);

  ImpulseFunction(const std::shared_ptr<mc_tasks::BSplineTrajectoryTask> & BSplineVel, const mc_rbdyn::Robot & robot, const mc_rbdyn::RobotFrame & frame, const Eigen::Vector3d normal , double lambda_high, double lambda_low, double c_res, double delta_t, double limit_multiplier, Eigen::VectorXd limit_high, Eigen::VectorXd limit_low, bool enforce_high_limit, double tau_high, double K, double * Activation_height );

  Eigen::VectorXd & TorqueLowerLimit(){ return limit_low_; }
  const Eigen::VectorXd & TorqueLowerLimit() const { return limit_low_; }

  Eigen::VectorXd & TorqueHigherLimit(){ return limit_high_; }
  const Eigen::VectorXd & TorqueHigherLimit() const { return limit_high_; }

  Eigen::VectorXd & EffectiveLambda(){ return lambda; }
  const Eigen::VectorXd & EffectiveLambda() const { return lambda; }

  Eigen::VectorXd & ImpulsiveTorquePrediction(){ return tau_imp_pred; }
  const Eigen::VectorXd & ImpulsiveTorquePrediction() const { return tau_imp_pred; }

  Eigen::VectorXd & ActualImpulsiveTorquePrediction(){ return tau_imp_act; }

  Eigen::VectorXd & ImpulsiveTorquePredictionDerivative(){ return tau_imp_deriv; }

  Eigen::VectorXd & ImpulsiveTorquePredictionDerivativeNum(){ return tau_imp_deriv_num; }

  Eigen::VectorXd & JointAcc();

  Eigen::VectorXd & JointAccNum();

  Eigen::VectorXd & JointVelNum();

  Eigen::VectorXd & RightSide(){ return constraint_right_side_; }
  const Eigen::VectorXd & RightSide() const { return constraint_right_side_; }

  void filterCutoffPeriod(double period) { q_d_filter_.cutoffPeriod(period); }
  double filterCutoffPeriod() const { return q_d_filter_.cutoffPeriod(); }
  mc_filter::LowPass<Eigen::VectorXd> & filter() { return q_d_filter_; }
  const mc_filter::LowPass<Eigen::VectorXd> & filter() const { return q_d_filter_; }

  Eigen::VectorXd last_joint_velocities_;
  
  Eigen::VectorXd end_effector_vel;

  Eigen::MatrixXd M_previous;
  
  double me_previous;
  Eigen::MatrixXd  jac_p;

protected:
  void updateb();

  void updateJacobian();

  void getLambda();

  int startParam;
  Eigen::MatrixXd pre_multiplier_;
  std::shared_ptr<mc_tasks::BSplineTrajectoryTask> BSplineVel_;
  const mc_rbdyn::Robot & robot_;
  mc_rbdyn::ConstRobotFramePtr frame_;
  const Eigen::Vector3d normal_;
  // const double lambda;
  const double lambda_high;
  const double lambda_low;
  const double c_res_;
  const double delta_t_;
  Eigen::VectorXd limit_high_;
  Eigen::VectorXd limit_low_;
  const bool enforce_high_limit_;
  bool linear_constraint_flag=false;

  Eigen::VectorXd margin_up_;
  Eigen::VectorXd margin_low_;
  std::vector<bool> high_lambda_latch_;
  Eigen::VectorXi high_lambda_latch_count_;

  // int high_lambda_latch_count_ = 0;
  const int high_lambda_latch_max_ = 10;
  const double limit_multiplier_;
  const int lambda_growing_steps = 10;

  double * Activation_height_;
  double K_;
  double tau_high_;

  Eigen::MatrixXd J_ddq;

  Eigen::VectorXd alpha_d;
  Eigen::VectorXd q_d;
  mc_filter::LowPass<Eigen::VectorXd> q_d_filter_{0.005, 0.015};
  Eigen::VectorXd q_dd;

  Eigen::VectorXd lambda;

  Eigen::MatrixXd linear_jacobian_;
  Eigen::MatrixXd linear_jacobiand_;
  double me_;
  double me_d_;
  Eigen::MatrixXd Mi_;

  Eigen::VectorXd me_d;
  Eigen::VectorXd tau_imp_true_force;
  Eigen::VectorXd tau_imp_pred;
  Eigen::VectorXd tau_imp_act;
  Eigen::VectorXd tau_imp_deriv;
  Eigen::VectorXd tau_imp_deriv_num;

  double Tau_max_initial=0.f; 
  double dmin=0.f;
  double dmax=0.f;

  Eigen::VectorXd num_qdd;
  Eigen::VectorXd num_qd;

  Eigen::VectorXd constraint_right_side_;

  // Implement a moving average filter on the acceleration error
  // std::vector<Eigen::VectorXd> acc_error_window_;
  // int acc_error_window_size_ = 3;

  rbd::Jacobian jac_;

  Eigen::Matrix<double, 3, 3> P_n;

  rbd::Coriolis coriolis_calculator_;

  /* Persisting tvm variables to avoid temporaries/dangling pointers */
  // tvm::VariablePtr q_ddot_var_;
  // tvm::VariablePtr q_dot_var_;

};

using ImpulseFunctionPtr = std::shared_ptr<ImpulseFunction>;

} // namespace mc_tvm
