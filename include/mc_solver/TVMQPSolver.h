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
    /** Weighted least squares (QP): priority level 0 is hard, the levels >= 1 are scalarized with weights (default) */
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

  /** Solving requirements of a constraint at the given priority level
   *
   * \param name Name of the constraint, for the error messages
   *
   * \param priority Priority level (0: highest)
   *
   * \param inequality True for an inequality constraint
   *
   * \throws if the priority is negative, or for an inequality at a priority > 0 with the weighted scheme (it only
   * supports equalities at levels > 0, use the hierarchical scheme)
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
  /** Solver scheme */
  tvm::scheme::WeightedLeastSquares solver_;
  /** Hierarchical scheme (created on demand) */
  std::unique_ptr<tvm::scheme::HierarchicalLeastSquares> hlsSolver_;
  Scheme scheme_ = Scheme::Weighted;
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
