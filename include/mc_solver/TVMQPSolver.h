/*
 * Copyright 2015-2022 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#pragma once

#include <mc_solver/ConstraintPart.h>
#include <mc_solver/QPSolver.h>

#include <mc_rtc/clock.h>

#include <tvm/ControlProblem.h>
#include <tvm/LinearizedControlProblem.h>
#include <tvm/scheme/HierarchicalLeastSquares.h>
#include <tvm/scheme/WeightedLeastSquares.h>
#include <vector>

namespace mc_tvm
{
struct DynamicFunction;
} // namespace mc_tvm

namespace mc_solver
{

/** Status of a monitored constraint after the last solve (see TVMQPSolver::monitorConstraint)
 *
 * Every row of the linearized constraint \f$ l \leq J x \leq u \f$ (or \f$ J x = e \f$) is evaluated at the solution
 * of the last solve. A row is active when \f$ J x \f$ is at one of its bounds (within the monitoring tolerance) and
 * violated when it is beyond. Rows with equal bounds (\f$ l = u \f$) and equality constraints are fixed rows: they are
 * never reported active, only their violation is reported.
 */
struct MC_SOLVER_DLLAPI ConstraintStatus
{
  /** Unique name of the constraint, e.g. kinematics_<robot>/position */
  std::string name;
  /** Name of each row (e.g. joint names), the row index if none were given */
  std::vector<std::string> rows;
  /** Priority level of the constraint in the problem */
  int priority = 0;
  /** True for an equality constraint */
  bool equality = false;
  /** Row activity: -1 at the lower bound, 1 at the upper bound, 0 inactive (or fixed row) */
  Eigen::VectorXd active;
  /** Row violation (>= 0): distance of J x beyond its bounds */
  Eigen::VectorXd violation;
  /** Number of active rows */
  int nActive = 0;
  /** Largest row violation */
  double maxViolation = 0.0;
  /** Names of the active rows, with the bound they are at */
  std::string activeRows() const;
};

/** This implements the QPSolver interface for the TVM backend
 *
 * This solver can accepts tasks and constraints from mc_rtc
 *
 */
struct MC_SOLVER_DLLAPI TVMQPSolver final : public QPSolver
{
  TVMQPSolver(mc_rbdyn::RobotsPtr robots, double timeStep);

  TVMQPSolver(double timeStep);

  ~TVMQPSolver() final = default;

  void setContacts(ControllerToken, const std::vector<mc_rbdyn::Contact> & contacts) final;

  const sva::ForceVecd desiredContactForce(const mc_rbdyn::Contact & id) const final;

  double solveTime() final;

  double solveAndBuildTime() final;

  /** Access the internal problem */
  inline tvm::LinearizedControlProblem & problem() noexcept { return problem_; }

  /** Resolution scheme of the problem */
  enum class Scheme
  {
    /** Weighted least squares (QP): priority level 0 is hard, the levels >= 1 are scalarized with weights (default).
     * Inequality constraints at a level >= 1 are soft: a slack variable makes the constraint always feasible and its
     * violation is penalized at the level of the constraint, with the weight SoftConstraintsOptions::weight (the QP
     * cannot become infeasible because of them). By default (SoftConstraintsOptions::hardFirst) they are first solved
     * as hard constraints, and the soft version is only solved when this fails */
    Weighted,
    /** Hierarchical least squares (LexLS): every priority level is solved strictly after the previous ones, each one
     * in the null space of the levels above; inequalities are allowed at every level and no level makes the problem
     * infeasible (the violation of a level that cannot be satisfied is minimized) */
    Hierarchical
  };

  /** Select the resolution scheme (can be changed between two iterations) */
  void scheme(Scheme s);

  /** Current resolution scheme */
  inline Scheme scheme() const noexcept { return scheme_; }

  /** Select the resolution scheme from its name: weighted or hierarchical */
  void scheme(const std::string & name);

  /** Options of the hierarchical solver (LexLS) */
  struct HierarchicalOptions
  {
    /** Start each solve from the active set and solution of the previous one */
    bool warmStart = true;
    /** Maximum number of factorizations (active set iterations) of a solve, the solve fails beyond */
    int maxFactorizations = 200;
  };

  /** Set the options of the hierarchical solver (takes effect at the next solve) */
  void hierarchicalOptions(const HierarchicalOptions & options);

  /** Load the options of the hierarchical solver from a configuration: { warm_start: bool, max_factorizations: int }
   */
  void hierarchicalOptions(const mc_rtc::Configuration & config);

  /** Options of the hierarchical solver */
  inline const HierarchicalOptions & hierarchicalOptions() const noexcept { return hlsOptions_; }

  /** QP solver used by the weighted scheme */
  enum class WeightedSolver
  {
    /** TVM's default solver (LSSOL, QLD or Quadprog, the first one TVM was built with) */
    Default,
    /** ProxQP (needs TVM built with TVM_WITH_PROXQP), see ProxQPOptions for its elastic mode */
    ProxQP
  };

  /** Select the QP solver of the weighted scheme (can be changed between two iterations) */
  void weightedSolver(WeightedSolver s);

  /** Select the QP solver of the weighted scheme from its name: default or proxqp */
  void weightedSolver(const std::string & name);

  /** QP solver of the weighted scheme */
  inline WeightedSolver weightedSolver() const noexcept { return weightedSolver_; }

  /** Options of ProxQP */
  struct ProxQPOptions
  {
    /** Elastic mode: when the constraints are infeasible, solve the problem with the closest feasible constraints
     * (smallest l2 shift of the constraints, equalities included) instead of failing. The solve then fails only on
     * numerical issues. relaxed() tells if the last solve was relaxed. */
    bool elastic = false;
    /** Absolute tolerance */
    double epsAbs = 1e-6;
    /** Maximum number of (outer) iterations */
    int maxIter = 1000;
    /** Maximum number of inner iterations per outer iteration (ProxQP default 1500): a solve performs at most
     * maxIter * maxIterIn iterations, which bounds its time when the problem is hard or infeasible */
    int maxIterIn = 100;
    /** Start each solve from the solution of the previous one */
    bool warmStart = true;
    /** In elastic mode, a solve stopped by maxIter is accepted as relaxed if its dual residual is below this value
     * (ProxQP does not always detect infeasibility), negative to disable */
    double elasticDualTolerance = 1e-6;
    /** Proximal parameter of ProxQP (its own default is 1e-6): small values converge much faster on badly
     * conditioned problems (very different task weights, contact forces with no cost) */
    double rho = 1e-8;
    /** Value added to the diagonal of the Hessian, relative to its largest diagonal element: regularizes the
     * variables with no cost (e.g. internal forces between the points of a contact), 0 to disable */
    double relativeDamping = 1e-8;
    /** Divide the cost by the largest diagonal element of its Hessian: same solution, tolerances relative to the
     * scale of the cost (large task weights) */
    bool normalizeCost = true;
    /** Recompute ProxQP's preconditioner at each solve instead of keeping the one of the first solve */
    bool updatePreconditioner = true;
  };

  /** Set the options of ProxQP (takes effect at the next solve) */
  void proxqpOptions(const ProxQPOptions & options);

  /** Load the options of ProxQP from a configuration:
   * { elastic: bool, eps_abs: double, max_iter: int, warm_start: bool, elastic_dual_tolerance: double } */
  void proxqpOptions(const mc_rtc::Configuration & config);

  /** Options of ProxQP */
  inline const ProxQPOptions & proxqpOptions() const noexcept { return proxqpOptions_; }

  /** True if the last solve of the weighted scheme succeeded by relaxing constraints: soft constraints (priority > 0)
   * violated after the failure of their hard version (SoftConstraintsOptions::hardFirst), or infeasible constraints
   * relaxed by ProxQP in elastic mode. Logged as QPSolver_relaxed */
  inline bool relaxed() const noexcept { return relaxed_; }

  /** Options of the inequality constraints with a priority > 0 (soft constraints of the weighted scheme) */
  struct SoftConstraintsOptions
  {
    /** Weight of the constraints relative to the tasks of the same level (applies to the constraints added after it is
     * set). Their violation is penalized with this weight, multiplied by the scalarization factor (1000) for each level
     * above the lowest one */
    double weight = 1.0;
    /** Solve the problem with these constraints as hard constraints first (fast: no slack variable, joint limits are
     * simple bounds), and with the soft constraints only if this fails. They are then kept strictly whenever possible.
     * If false, they are always soft: they can be violated when the gain on the tasks is worth it (weight) */
    bool hardFirst = true;
    /** Slack variables of a soft constraint */
    enum class Slack
    {
      /** One slack variable per constraint: its largest violation is penalized (much smaller QP, but a violated row
       * lets every row of the constraint be violated as much). Default, suited to hardFirst where the soft version is
       * an emergency fallback that must stay fast */
      Constraint,
      /** One slack variable per row: the violation of every row is penalized (larger QP: one variable per row) */
      Row
    };
    Slack slack = Slack::Constraint;
  };

  /** Set the options of the soft constraints
   *
   * \throws if the weight is not > 0
   */
  void softConstraints(const SoftConstraintsOptions & options);

  /** Set the options of the soft constraints from a configuration: weight, hard_first, slack (constraint or row) */
  void softConstraints(const mc_rtc::Configuration & config);

  /** Options of the soft constraints */
  inline const SoftConstraintsOptions & softConstraints() const noexcept { return softOptions_; }

  /** Solving requirements of a constraint at the given priority level
   *
   * \param name Name of the constraint, for the error messages
   *
   * \param priority Priority level (0: highest)
   *
   * \param inequality True for an inequality constraint
   *
   * An inequality at a priority > 0 gets the weight softConstraints().weight: with the weighted scheme it is a soft
   * constraint whose violation is penalized with this weight, among the objectives of its level.
   *
   * \throws if the priority is negative
   */
  tvm::requirements::SolvingRequirements constraintRequirements(const std::string & name,
                                                                int priority,
                                                                bool inequality) const;

  /** Register a constraint (or task) of the problem for monitoring
   *
   * Registering is cheap and done by the constraint sets of mc_rtc whether monitoring is enabled or not: the status is
   * only computed when monitoring is enabled (see monitorConstraints). An entry is dropped once its task is no longer
   * in the problem, registering a task already registered (or a name already used) replaces the previous entry.
   *
   * \param name Unique name, e.g. kinematics_<robot>/position
   *
   * \param task Task (or constraint) as returned by problem().add
   *
   * \param rows Optional name of each row of the constraint (e.g. joint names)
   */
  void monitorConstraint(const std::string & name,
                         const tvm::TaskWithRequirementsPtr & task,
                         std::vector<std::string> rows = {});

  /** Enable/disable the computation of the constraints status after each solve
   *
   * \param log Add the status of every monitored constraint to the log: QPConstraint_<name>_active (-1/0/1 per row),
   * QPConstraint_<name>_violation (per row), QPConstraint_<name>_nActive and QPConstraint_<name>_maxViolation. Disabled
   * by default.
   *
   * \param gui Add a table of the monitored constraints to the GUI (Solver > Constraints). Disabled by default.
   *
   * \param tolerance A row is active when J x is within tolerance * max(1, |bound|) of its bound
   */
  void monitorConstraints(bool log, bool gui, double tolerance = 1e-6);

  /** Load the monitoring options (log, gui, tolerance) from a configuration */
  void monitorConstraints(const mc_rtc::Configuration & config);

  /** True if the constraints status is computed after each solve */
  inline bool monitoringConstraints() const noexcept { return monitorLog_ || monitorGui_; }

  /** Status of the monitored constraints after the last solve (empty if monitoring is disabled) */
  std::vector<ConstraintStatus> constraintsStatus() const;

  /** Name of each degree of freedom of a robot, in the order of its tvm variables (joint name, <joint>_<k> for a
   * joint with several dofs), to name the rows of a monitored constraint
   *
   * \param floatingBase Include the floating base dofs (<joint>_0 .. <joint>_5) first, otherwise only the joints
   */
  static std::vector<std::string> dofNames(const mc_rbdyn::Robot & robot, bool floatingBase);

  /** Access the internal problem (const) */
  inline const tvm::LinearizedControlProblem & problem() const noexcept { return problem_; }

  /** Helper to get a \ref TVMQPSolver from a \ref QPSolver instance
   *
   * The caller should make sure the cast is valid by checking the QPSolver backend.
   *
   * In debug the program will abort otherwise, in release UB abounds
   */
  static inline TVMQPSolver & from_solver(QPSolver & solver) noexcept
  {
    assert(solver.backend() == QPSolver::Backend::TVM);
    return static_cast<TVMQPSolver &>(solver);
  }

  /** Helper to get a \ref TVMQPSolver from a \ref QPSolver instance
   *
   * The caller should make sure the cast is valid by checking the QPSolver backend.
   *
   * In debug the program will abort otherwise, in release UB abounds
   */
  static inline const TVMQPSolver & from_solver(const QPSolver & solver) noexcept
  {
    assert(solver.backend() == QPSolver::Backend::TVM);
    return static_cast<const TVMQPSolver &>(solver);
  }

private:
  /** Control problem */
  tvm::LinearizedControlProblem problem_;
  /** Weighted scheme (with hard inequalities if softOptions_.hardFirst) */
  std::unique_ptr<tvm::scheme::WeightedLeastSquares> solver_;
  /** Weighted scheme with soft inequalities, solved when solver_ fails (softOptions_.hardFirst only) */
  std::unique_ptr<tvm::scheme::WeightedLeastSquares> softSolver_;
  /** True if the last solve used softSolver_ */
  bool softFallback_ = false;
  /** Logger with the QPSolver_relaxed entry */
  const mc_rtc::Logger * relaxedLogger_ = nullptr;
  /** True if the problem has inequality constraints with a priority > 0 */
  bool hasSoftInequalities() const;
  WeightedSolver weightedSolver_ = WeightedSolver::Default;
  ProxQPOptions proxqpOptions_;
  bool relaxed_ = false;
  /** (Re)create the weighted scheme with the current solver and options */
  void makeWeightedSolver();
  /** Update relaxed_ after a solve of the weighted scheme */
  void updateRelaxed();
  /** Hierarchical scheme (created on demand) */
  std::unique_ptr<tvm::scheme::HierarchicalLeastSquares> hlsSolver_;
  Scheme scheme_ = Scheme::Weighted;
  /** Options of the inequality constraints with a priority > 0 */
  SoftConstraintsOptions softOptions_;
  /** Options of the hierarchical scheme */
  HierarchicalOptions hlsOptions_;
  /** (Re)create the hierarchical scheme with the current options */
  void makeHierarchicalSolver();

  /** Monitored constraints */
  struct MonitoredConstraint
  {
    tvm::TaskWithRequirementsPtr task;
    ConstraintStatus status;
    bool logged = false;
  };
  // Shared pointers: the log entries and GUI keep a reference to their entry
  std::vector<std::shared_ptr<MonitoredConstraint>> monitored_;
  bool monitorLog_ = false;
  bool monitorGui_ = false;
  double monitorTolerance_ = 1e-6;
  /** Compute the status of the monitored constraints (after a solve) */
  void updateConstraintsStatus();
  /** Add/remove the log entries of a monitored constraint */
  void addMonitorLog(MonitoredConstraint & m);
  void removeMonitorLog(MonitoredConstraint & m);
  /** Add/remove the GUI of the monitored constraints */
  void addMonitorGui();
  void removeMonitorGui();
  /** Contact data on the solver side */
  struct ContactData
  {
    /** Contact function in the solver */
    tvm::TaskWithRequirementsPtr contactConstraint_;
    /** Force variables on r1 side (if any) */
    tvm::VariableVector f1_;
    /** Constraints on f1 */
    std::vector<tvm::TaskWithRequirementsPtr> f1Constraints_;
    /** Force variables on r2 side (if any) */
    tvm::VariableVector f2_;
    /** Constraints on f2 */
    std::vector<tvm::TaskWithRequirementsPtr> f2Constraints_;
  };
  /** Related contact functions */
  std::vector<ContactData> contactsData_;

  /** Runtime of the latest run call */
  mc_rtc::duration_ms solve_dt_{0};

  /** Common part of control loop */
  bool runCommon();
  /** Run without feedback (open-loop) */
  bool runOpenLoop();
  /** Run without feedback (open-loop) but with the real floating base */
  bool runOpenLoopWithRealFloatingBase();
  bool lowPassFilterStateInitialized_ = false;

  std::vector<std::vector<double>> alphaDFiltered_;
  std::vector<std::vector<double>> alphaFiltered_;
  std::vector<std::vector<double>> qFiltered_;

  std::vector<std::vector<double>> alphaDPrev_;
  std::vector<std::vector<double>> alphaPrev_;
  std::vector<std::vector<double>> qPrev_;

  std::vector<std::vector<std::vector<double>>> q_hist_;
  std::vector<std::vector<std::vector<double>>> a_hist_;

  /** Run with encoders' feedback */
  bool runJointsFeedback(bool wVelocity);

  /**
   * WARNING EXPERIMENTAL
   *
   * Runs the QP on an estimated robot state.
   *
   * Uses the real robot state (mbc.q and mbc.alpha) from realRobots() instances.
   * It is the users responsibility to ensure that the real robot instance is properly estimated
   * and filled. Typically, this will be done through the Observers pipeline.
   * For example, the following pipeline provides a suitable state:
   *
   * \code{.yaml}
   * RunObservers: [Encoder, KinematicInertial]
   * UpdateObservers: [Encoder, KinematicInertial]
   * \endcode
   *
   * @param integrateControlState If true, integration is performed over the control state, otherwise over the observed
   * state
   *
   * @return True if successful, false otherwise
   */
  bool runClosedLoop(bool integrateControlState);

  /** Update a robot from the optimization result */
  void updateRobot(mc_rbdyn::Robot & robot);

  /** Feedback data */
  std::vector<std::vector<double>> prev_encoders_{};
  std::vector<std::vector<double>> encoders_alpha_{};
  std::vector<std::vector<std::vector<double>>> control_q_{};
  std::vector<std::vector<std::vector<double>>> control_alpha_{};

  /** Dynamics constraint currently active for robots in the solver */
  std::unordered_map<std::string, DynamicsConstraint *> dynamics_;

  bool run_impl(FeedbackType fType = FeedbackType::None) final;

  void addDynamicsConstraint(mc_solver::DynamicsConstraint * dynamics) final;

  void removeDynamicsConstraint(mc_solver::ConstraintSet * maybe_dynamics) final;
  void removeDynamicsConstraint(mc_solver::DynamicsConstraint * dyn);

  size_t getContactIdx(const mc_rbdyn::Contact & contact);
  void addContact(const mc_rbdyn::Contact & contact);
  using ContactIterator = std::vector<mc_rbdyn::Contact>::iterator;
  ContactIterator removeContact(size_t idx);
  std::tuple<size_t, bool> addVirtualContactImpl(const mc_rbdyn::Contact & contact);
  void addContactToDynamics(const std::string & robot,
                            const mc_rbdyn::RobotFrame & frame,
                            const std::vector<sva::PTransformd> & points,
                            tvm::VariableVector & forces,
                            std::vector<tvm::TaskWithRequirementsPtr> & constraints,
                            const Eigen::MatrixXd & frictionCone,
                            double dir);
};

/** Helper to get a \ref TVMQPSolver from a \ref QPSolver instance
 *
 * The caller should make sure the cast is valid by checking the QPSolver backend.
 *
 * In debug the program will abort otherwise, in release UB abounds
 */
inline TVMQPSolver & tvm_solver(QPSolver & solver) noexcept
{ return TVMQPSolver::from_solver(solver); }

/* const version */
inline const TVMQPSolver & tvm_solver(const QPSolver & solver) noexcept
{ return TVMQPSolver::from_solver(solver); }

} // namespace mc_solver
