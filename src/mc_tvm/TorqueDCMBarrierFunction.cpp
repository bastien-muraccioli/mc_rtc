/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_tvm/TorqueDCMBarrierFunction.h>

#include <mc_tvm/Robot.h>
#include <mc_tvm/RobotFrame.h>

#include <mc_rbdyn/Robot.h>
#include <mc_rtc/logging.h>

#include <tvm/Variable.h>

namespace mc_tvm
{

TorqueDCMBarrierFunction::TorqueDCMBarrierFunction(const mc_rbdyn::Robot & robot,
                                                   const std::vector<const mc_rbdyn::RobotFrame *> & contactFrames,
                                                   int maxEdges,
                                                   tvm::VariablePtr slack)
: tvm::function::abstract::LinearFunction(maxEdges + static_cast<int>(contactFrames.size())), robot_(robot),
  com_(robot.tvmRobot().comAlgo()), contactFrames_(contactFrames), activeContacts_(contactFrames.size(), false),
  slack_(std::move(slack)), maxEdges_(maxEdges), normals_(Eigen::MatrixX2d::Zero(maxEdges, 2)),
  offsets_(Eigen::VectorXd::Zero(maxEdges)), A_(Eigen::MatrixXd::Zero(3, robot.mb().nrDof())),
  Fz_(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(contactFrames.size()), robot.mb().nrDof())),
  fz0_(Eigen::VectorXd::Zero(static_cast<Eigen::Index>(contactFrames.size()))),
  normalForceOffsets_(Eigen::VectorXd::Zero(static_cast<Eigen::Index>(contactFrames.size())))
{
  if(maxEdges_ < 3) { mc_rtc::log::error_and_throw("[TorqueDCMBarrierFunction] maxEdges must be >= 3"); }
  auto & tvm_robot = robot.tvmRobot();
  registerUpdates(Update::Jacobian, &TorqueDCMBarrierFunction::updateJacobian, Update::B,
                  &TorqueDCMBarrierFunction::updateb);
  addOutputDependency<TorqueDCMBarrierFunction>(Output::Jacobian, Update::Jacobian);
  addOutputDependency<TorqueDCMBarrierFunction>(Output::B, Update::B);
  // A and a are computed together in the Jacobian update
  addInternalDependency<TorqueDCMBarrierFunction>(Update::B, Update::Jacobian);
  addInputDependency<TorqueDCMBarrierFunction>(Update::Jacobian, tvm_robot, Robot::Output::H);
  addInputDependency<TorqueDCMBarrierFunction>(Update::Jacobian, tvm_robot, Robot::Output::C);
  addInputDependency<TorqueDCMBarrierFunction>(Update::Jacobian, tvm_robot, Robot::Output::ExternalForces);
  addInputDependency<TorqueDCMBarrierFunction>(Update::Jacobian, com_, mc_tvm::CoM::Output::Jacobian);
  addInputDependency<TorqueDCMBarrierFunction>(Update::Jacobian, com_, mc_tvm::CoM::Output::NormalAcceleration);
  addInputDependency<TorqueDCMBarrierFunction>(Update::B, com_, mc_tvm::CoM::Output::CoM);
  addInputDependency<TorqueDCMBarrierFunction>(Update::B, com_, mc_tvm::CoM::Output::Velocity);
  for(const auto & f : contactFrames_)
  {
    if(&f->robot() != &robot)
    {
      mc_rtc::log::error_and_throw("[TorqueDCMBarrierFunction] Contact frame {} does not belong to {}", f->name(),
                                   robot.name());
    }
    addInputDependency<TorqueDCMBarrierFunction>(Update::Jacobian, f->tvm_frame(),
                                                 mc_tvm::RobotFrame::Output::Jacobian);
    addInputDependency<TorqueDCMBarrierFunction>(Update::Jacobian, f->tvm_frame(),
                                                 mc_tvm::RobotFrame::Output::NormalAcceleration);
  }
  addVariable(tvm_robot.tau(), true);
  if(slack_)
  {
    if(slack_->size() != size())
    {
      mc_rtc::log::error_and_throw("[TorqueDCMBarrierFunction] slack size ({}) must be maxEdges + number of contact "
                                   "frames ({})",
                                   slack_->size(), size());
    }
    addVariable(slack_, true);
    jacobian_[slack_.get()] = Eigen::MatrixXd::Identity(size(), size());
    jacobian_[slack_.get()].properties(tvm::internal::MatrixProperties::IDENTITY);
  }
  velocity_.setZero();
}

void TorqueDCMBarrierFunction::activeContacts(const std::vector<bool> & active)
{
  if(active.size() != contactFrames_.size())
  {
    mc_rtc::log::error_and_throw("[TorqueDCMBarrierFunction] {} contact flags given for {} contact frames",
                                 active.size(), contactFrames_.size());
  }
  activeContacts_ = active;
}

void TorqueDCMBarrierFunction::normalForceOffsets(const Eigen::VectorXd & fz)
{
  if(fz.size() != normalForceOffsets_.size())
  {
    mc_rtc::log::error_and_throw("[TorqueDCMBarrierFunction] {} normal force offsets given for {} contact frames",
                                 fz.size(), normalForceOffsets_.size());
  }
  normalForceOffsets_ = fz;
}

Eigen::VectorXd TorqueDCMBarrierFunction::predictedNormalForces(const Eigen::VectorXd & tau) const
{
  Eigen::VectorXd fz = Fz_ * tau + fz0_ + normalForceOffsets_;
  for(size_t i = 0; i < activeContacts_.size(); ++i)
  {
    if(!activeContacts_[i]) { fz(static_cast<Eigen::Index>(i)) = 0.0; }
  }
  return fz;
}

void TorqueDCMBarrierFunction::supportPolygon(const std::vector<Eigen::Vector2d> & vertices)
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
    const Eigen::Vector2d normal(-e.y() / len, e.x() / len); // counter-clockwise: interior on the left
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

void TorqueDCMBarrierFunction::disable()
{
  nEdges_ = 0;
  normals_.setZero();
  offsets_.setZero();
}

bool TorqueDCMBarrierFunction::active() const noexcept
{
  if(nEdges_ == 0) { return false; }
  for(bool a : activeContacts_)
  {
    if(a) { return true; }
  }
  return false;
}

void TorqueDCMBarrierFunction::omega(double w)
{
  if(w <= 0) { mc_rtc::log::error_and_throw("[TorqueDCMBarrierFunction] omega must be > 0, got {}", w); }
  omega_ = w;
}

Eigen::Vector2d TorqueDCMBarrierFunction::dcm() const
{ return (com_.com() + com_.velocity() / omega_).head<2>(); }

double TorqueDCMBarrierFunction::minMargin() const
{
  if(nEdges_ == 0) { return 0.0; }
  const Eigen::Vector2d xi = dcm();
  return (normals_.topRows(nEdges_) * xi - offsets_.head(nEdges_)).minCoeff();
}

Eigen::Vector3d TorqueDCMBarrierFunction::predictedCoMAcceleration(const Eigen::VectorXd & tau) const
{ return A_ * tau + a_; }

void TorqueDCMBarrierFunction::updateJacobian()
{
  auto & J = jacobian_[robot_.tvmRobot().tau().get()];
  if(!active())
  {
    J.setZero();
    A_.setZero();
    a_.setZero();
    Fz_.setZero();
    fz0_.setZero();
    return;
  }
  const auto & tvm_robot = robot_.tvmRobot();
  const int nDof = robot_.mb().nrDof();
  const Eigen::MatrixXd & M = tvm_robot.H();
  const Eigen::VectorXd h = tvm_robot.C() - tvm_robot.tauExternal();
  const Eigen::MatrixXd & Jcom = com_.jacobian();
  const Eigen::Vector3d JdotQdotCom = com_.normalAcceleration();

  // Stacked contact Jacobians and drift terms of the active contacts
  int nC = 0;
  for(bool a : activeContacts_) { nC += a ? 6 : 0; }
  Eigen::MatrixXd Jc(nC, nDof);
  Eigen::VectorXd JdotQdotC(nC);
  int row = 0;
  for(size_t i = 0; i < contactFrames_.size(); ++i)
  {
    if(!activeContacts_[i]) { continue; }
    const auto & tf = contactFrames_[i]->tvm_frame();
    Jc.middleRows(row, 6) = tf.jacobian();
    JdotQdotC.segment(row, 6) = tf.normalAcceleration().vector();
    row += 6;
  }

  Eigen::LDLT<Eigen::MatrixXd> Mldlt(M);
  const Eigen::MatrixXd MinvJcT = Mldlt.solve(Jc.transpose()); // nDof x nC
  const Eigen::MatrixXd MinvJcomT = Mldlt.solve(Jcom.transpose()); // nDof x 3
  // Lambda_c = (Jc M^-1 Jc^T)^-1 (slightly damped: the two feet contacts can be close to redundant)
  Eigen::MatrixXd JcMinvJcT = Jc * MinvJcT;
  JcMinvJcT.diagonal().array() += 1e-8;
  const Eigen::LDLT<Eigen::MatrixXd> LambdaInv(JcMinvJcT);
  // Jcom (M^-1 - M^-1 Jc^T Lambda Jc M^-1) = (M^-1 Jcom^T)^T - (Jcom M^-1 Jc^T) Lambda (Jc M^-1)
  const Eigen::MatrixXd JcomMinvJcT = Jcom * MinvJcT; // 3 x nC
  const Eigen::MatrixXd LambdaJcMinv = LambdaInv.solve(MinvJcT.transpose()); // nC x nDof
  A_ = MinvJcomT.transpose() - JcomMinvJcT * LambdaJcMinv;
  // c_ddot = A (tau - h) - Jcom M^-1 Jc^T Lambda Jcdot qdot + Jcomdot qdot
  a_ = -A_ * h + JdotQdotCom - JcomMinvJcT * LambdaInv.solve(JdotQdotC);

  // Contact forces (in addition to the ones already in tau_ext): f = -Lambda Jc M^-1 tau + Lambda (Jc M^-1 h - Jcdot
  // qdot); per contact [moment; force] in world orientation, normal force: row 5
  const Eigen::VectorXd f0 = LambdaJcMinv * h - LambdaInv.solve(JdotQdotC);
  Fz_.setZero();
  fz0_.setZero();
  row = 0;
  for(size_t i = 0; i < contactFrames_.size(); ++i)
  {
    if(!activeContacts_[i]) { continue; }
    const auto k = static_cast<Eigen::Index>(i);
    Fz_.row(k) = -LambdaJcMinv.row(row + 5);
    fz0_(k) = f0(row + 5);
    row += 6;
  }

  J.topRows(maxEdges_).noalias() = normals_ * A_.topRows<2>() / omega_;
  J.bottomRows(Fz_.rows()) = Fz_;
}

void TorqueDCMBarrierFunction::updateb()
{
  const bool on = active();
  const Eigen::Vector2d xi = dcm();
  const Eigen::Vector2d drift = a_.head<2>() / omega_ + com_.velocity().head<2>();
  for(int i = 0; i < maxEdges_; ++i)
  {
    if(on && i < nEdges_)
    {
      const Eigen::Vector2d n = normals_.row(i).transpose();
      b_(i) = n.dot(drift) + gamma_ * (n.dot(xi) - offsets_(i));
    }
    else
    {
      b_(i) = 1.0;
    }
  }
  // Unilaterality: the total normal force fz(tau) = Fz tau + fz0 + offset must not go below what the reference
  // torque gives (or 0): fz(tau) - min(0, fz(tau_ref)) >= 0. The barrier correction cannot make a foot pull, while the
  // reference torque may unload a foot (e.g. to step).
  for(size_t i = 0; i < contactFrames_.size(); ++i)
  {
    const auto k = static_cast<Eigen::Index>(i);
    const auto r = maxEdges_ + k;
    if(on && activeContacts_[i])
    {
      const double fzBase = fz0_(k) + normalForceOffsets_(k);
      const double fzRef = referenceTorque_ ? Fz_.row(k).dot(*referenceTorque_) + fzBase : fzBase;
      b_(r) = fzBase - std::min(0.0, fzRef);
    }
    else
    {
      b_(r) = 1.0;
    }
  }
}

} // namespace mc_tvm
