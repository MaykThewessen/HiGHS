#ifndef HIPO_FACTORHIGHS_SOLVER_H
#define HIPO_FACTORHIGHS_SOLVER_H

#include <algorithm>
#include <atomic>

#include "Info.h"
#include "IpmData.h"
#include "LinearSolver.h"
#include "Model.h"
#include "ipm/hipo/auxiliary/IntConfig.h"
#include "ipm/hipo/factorhighs/FactorHiGHS.h"

namespace hipo {

class FactorHiGHSSolver : public LinearSolver {
  // object to perform factorisation
  FHsolver FH_;

  // symbolic factorisation
  Symbolic S_;
  bool symbolic_valid_ = false;

  // normal equations data
  std::vector<Int> ptrNE_;
  std::vector<Int> rowsNE_;
  std::vector<double> valNE_;
  std::vector<Int> ptrA_rw_, idxA_rw_;
  std::vector<Int> corr_A_;
  std::atomic<Int64> NE_nz_limit_{kHighsIInf};

  // augmented system data
  std::vector<Int> ptrAS_;
  std::vector<Int> rowsAS_;
  std::vector<double> valAS_;

  const Regularisation& regul_;

  Info& info_;
  IpmData& data_;
  const LogHighs& log_;

  const Model& model_;
  const HighsSparseMatrix& A_;
  const HighsHessian& Q_;
  const Int mA_, nA_, nzA_, nzQ_;

  Options& options_;
  std::string ordering_AS_ = "none";
  std::string ordering_NE_ = "none";

  Int chooseNla();
  Int setNla();
  void setParallel();
  Int chooseOrdering(const std::vector<Int>& rows, const std::vector<Int>& ptr,
                     const std::vector<Int>& signs, Symbolic& S,
                     std::string& ordering, const std::string& nla);

  Int buildNEstructure();
  Int buildNEvalues(const std::vector<double>& scaling);
  void freeNEmemory();

  Int buildASstructure();
  Int buildASvalues(const std::vector<double>& scaling);
  void freeASmemory();

  Int analyseAS(Symbolic& S);
  Int analyseNE(Symbolic& S);

 public:
  FactorHiGHSSolver(Options& options, const Model& model,
                    const Regularisation& regul, Info& info, IpmData& record,
                    const LogHighs& log);

  // Override functions
  Int factorAS(const std::vector<double>& scaling) override;
  Int factorNE(const std::vector<double>& scaling) override;
  Int solveNE(const std::vector<double>& rhs,
              std::vector<double>& lhs) override;
  Int solveAS(const std::vector<double>& rhs_x,
              const std::vector<double>& rhs_y, std::vector<double>& lhs_x,
              std::vector<double>& lhs_y) override;
  Int setup() override;
  void clear() override;
  void invalidateSymbolic();

  // Transfer cached symbolic factorization from another solver instance.
  // Used when reuse_symbolic is enabled to avoid recomputing the analyse phase.
  void adoptSymbolic(Symbolic&& S, bool valid, const std::string& nla,
                     const std::string& ordering_AS,
                     const std::string& ordering_NE);

  // Extract the current symbolic factorization state for transfer.
  // Note: this copies S_ because the solver still needs it for the current
  // solve. The copy is done once after setup, not on every iteration.
  Symbolic copySymbolic() const { return S_; }
  bool isSymbolicValid() const { return symbolic_valid_; }
  const std::string& getOrderingAS() const { return ordering_AS_; }
  const std::string& getOrderingNE() const { return ordering_NE_; }
  double flops() const override;
  double spops() const override;
  double nz() const override;
  void getReg(std::vector<double>& reg) override;
};

}  // namespace hipo

#endif
