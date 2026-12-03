/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_tvm/DCMBarrierFunction.h>

#include <mc_tvm/Robot.h>

#include <mc_rtc/logging.h>

#include <tvm/Variable.h>

namespace mc_tvm
{

DCMBarrierFunction::DCMBarrierFunction(const mc_rbdyn::Robot & robot, int maxEdges, tvm::VariablePtr slack)
: tvm::function::abstract::LinearFunction(maxEdges), com_(robot.tvmRobot().comAlgo()), slack_(std::move(slack)),
  maxEdges_(maxEdges), normals_(Eigen::MatrixX2d::Zero(maxEdges, 2)), offsets_(Eigen::VectorXd::Zero(maxEdges))
{
  if(maxEdges_ < 3) { mc_rtc::log::error_and_throw("[DCMBarrierFunction] maxEdges must be >= 3"); }
  registerUpdates(Update::Jacobian, &DCMBarrierFunction::updateJacobian, Update::B, &DCMBarrierFunction::updateb);
  addOutputDependency<DCMBarrierFunction>(Output::Jacobian, Update::Jacobian);
  addOutputDependency<DCMBarrierFunction>(Output::B, Update::B);
  addInputDependency<DCMBarrierFunction>(Update::Jacobian, com_, mc_tvm::CoM::Output::Jacobian);
  addInputDependency<DCMBarrierFunction>(Update::B, com_, mc_tvm::CoM::Output::CoM);
  addInputDependency<DCMBarrierFunction>(Update::B, com_, mc_tvm::CoM::Output::Velocity);
  addInputDependency<DCMBarrierFunction>(Update::B, com_, mc_tvm::CoM::Output::NormalAcceleration);
  addVariable(tvm::dot(com_.robot().q(), 2), true);
  if(slack_)
  {
    if(slack_->size() != maxEdges_)
    {
      mc_rtc::log::error_and_throw("[DCMBarrierFunction] slack size ({}) must be maxEdges ({})", slack_->size(),
                                   maxEdges_);
    }
    addVariable(slack_, true);
    jacobian_[slack_.get()] = Eigen::MatrixXd::Identity(maxEdges_, maxEdges_);
    jacobian_[slack_.get()].properties(tvm::internal::MatrixProperties::IDENTITY);
  }
  velocity_.setZero();
}

void DCMBarrierFunction::supportPolygon(const std::vector<Eigen::Vector2d> & vertices)
{
  const int n = static_cast<int>(vertices.size());
  if(n < 3)
  {
    disable();
    return;
  }
  nEdges_ = 0;
  for(int k = 0; k < n && nEdges_ < maxEdges_; ++k)
  {
    const Eigen::Vector2d & a = vertices[static_cast<size_t>(k)];
    const Eigen::Vector2d & b = vertices[static_cast<size_t>((k + 1) % n)];
    const Eigen::Vector2d e = b - a;
    const double len = e.norm();
    if(len < 1e-9) { continue; }
    // Counter-clockwise polygon: the interior is on the left of each edge
    const Eigen::Vector2d normal(-e.y() / len, e.x() / len);
    normals_.row(nEdges_) = normal.transpose();
    offsets_(nEdges_) = normal.dot(a);
    ++nEdges_;
  }
  for(int i = nEdges_; i < maxEdges_; ++i)
  {
    normals_.row(i).setZero();
    offsets_(i) = 0.0;
  }
}

void DCMBarrierFunction::disable()
{
  nEdges_ = 0;
  normals_.setZero();
  offsets_.setZero();
}

void DCMBarrierFunction::omega(double w)
{
  if(w <= 0) { mc_rtc::log::error_and_throw("[DCMBarrierFunction] omega must be > 0, got {}", w); }
  omega_ = w;
}

Eigen::Vector2d DCMBarrierFunction::dcm() const
{ return (com_.com() + com_.velocity() / omega_).head<2>(); }

Eigen::VectorXd DCMBarrierFunction::margins() const
{
  const Eigen::Vector2d xi = dcm();
  return normals_.topRows(nEdges_) * xi - offsets_.head(nEdges_);
}

double DCMBarrierFunction::minMargin() const
{
  if(nEdges_ == 0) { return 0.0; }
  return margins().minCoeff();
}

void DCMBarrierFunction::updateJacobian()
{
  // (1 / omega) n_i^T J_c(xy) qdd; inactive rows are zero
  auto & J = jacobian_[com_.robot().alphaD().get()];
  J.noalias() = normals_ * com_.jacobian().topRows<2>() / omega_;
}

void DCMBarrierFunction::updateb()
{
  const Eigen::Vector2d xi = dcm();
  const Eigen::Vector2d drift = com_.normalAcceleration().head<2>() / omega_ + com_.velocity().head<2>();
  for(int i = 0; i < maxEdges_; ++i)
  {
    if(i < nEdges_)
    {
      const Eigen::Vector2d n = normals_.row(i).transpose();
      b_(i) = n.dot(drift) + gamma_ * (n.dot(xi) - offsets_(i));
    }
    else
    {
      b_(i) = 1.0;
    } // inactive row: 0 qdd + 1 >= 0
  }
}

} // namespace mc_tvm
