/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_tvm/CoM.h>
#include <mc_tvm/api.h>

#include <mc_rbdyn/fwd.h>

#include <tvm/function/abstract/LinearFunction.h>

namespace mc_tvm
{

/** Control barrier function keeping the DCM (capture point) of a robot in a convex support polygon.
 *
 * With the horizontal DCM \f$\xi = c + \dot{c} / \omega\f$ and an edge \f$i\f$ of the polygon (inward normal
 * \f$n_i\f$, offset \f$o_i\f$), the barrier is \f$h_i = n_i^T \xi - o_i \geq 0\f$. Since \f$\dot{\xi} = \dot{c} +
 * \ddot{c} / \omega\f$ depends on \f$\ddot{c} = J_c \ddot{q} + \dot{J}_c \dot{q}\f$, the CBF condition \f$\dot{h}_i +
 * \gamma h_i \geq 0\f$ is linear in \f$\ddot{q}\f$:
 *
 *   \f[ \frac{1}{\omega} n_i^T J_c \ddot{q} + n_i^T \left(\frac{\dot{J}_c \dot{q}}{\omega} + \dot{c}\right) + \gamma
 *   h_i + s_i \geq 0 \f]
 *
 * This function is the left-hand side (to be constrained \f$\geq 0\f$). The optional slack \f$s \geq 0\f$ makes the
 * barrier soft (it is then minimized in a task). The function has a fixed number of rows (maximum number of edges):
 * the unused rows are inactive (zero Jacobian, positive constant).
 *
 * The barrier acts on \f$\ddot{c}\f$, which only the contact forces can change: it is meaningful when the robot has
 * contacts in the dynamics.
 */
struct MC_TVM_DLLAPI DCMBarrierFunction : public tvm::function::abstract::LinearFunction
{
public:
  using Output = tvm::function::abstract::LinearFunction::Output;
  DISABLE_OUTPUTS(Output::JDot)
  SET_UPDATES(DCMBarrierFunction, Jacobian, B)

  /** Constructor
   *
   * \param robot Robot whose DCM is constrained
   *
   * \param maxEdges Maximum number of edges of the support polygon (number of rows)
   *
   * \param slack Slack variable (size maxEdges) relaxing the barrier, nullptr for a hard barrier
   */
  DCMBarrierFunction(const mc_rbdyn::Robot & robot, int maxEdges, tvm::VariablePtr slack = nullptr);

  /** Set the support polygon (horizontal, world frame), vertices in counter-clockwise order
   *
   * Fewer than 3 vertices disables the barrier (all rows inactive). Extra edges beyond maxEdges are ignored.
   */
  void supportPolygon(const std::vector<Eigen::Vector2d> & vertices);

  /** Disable the barrier (all rows inactive) */
  void disable();

  /** True if a support polygon is set */
  bool active() const noexcept { return nEdges_ > 0; }

  /** Natural frequency \f$\omega = \sqrt{g / z}\f$ of the LIPM (must be > 0) */
  void omega(double w);
  double omega() const noexcept { return omega_; }

  /** CBF gain \f$\gamma\f$ [1/s] */
  void gamma(double g) noexcept { gamma_ = g; }
  double gamma() const noexcept { return gamma_; }

  /** Current horizontal DCM */
  Eigen::Vector2d dcm() const;

  /** Current barrier values \f$h_i\f$ of the active edges (distance of the DCM to each edge, > 0 inside) */
  Eigen::VectorXd margins() const;

  /** Smallest barrier value (distance to the closest edge, < 0 outside), 0 if inactive */
  double minMargin() const;

protected:
  void updateJacobian();
  void updateb();

  mc_tvm::CoM & com_;
  tvm::VariablePtr slack_;
  int maxEdges_;
  int nEdges_ = 0;
  Eigen::MatrixX2d normals_; // inward normals (maxEdges x 2)
  Eigen::VectorXd offsets_; // h_i = n_i^T xi - o_i
  double omega_ = 3.0;
  double gamma_ = 5.0;
};

using DCMBarrierFunctionPtr = std::shared_ptr<DCMBarrierFunction>;

} // namespace mc_tvm
