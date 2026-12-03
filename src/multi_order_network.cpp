#include "multi_order_network.hpp"
#include "utilities.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>



namespace nb = nanobind;


// ============================================================================
// MultiOrderNetwork
// ============================================================================
// Manages a collection of TransitionMatrix instances at different Markov orders
// (1st-order, 2nd-order, ..., k-th-order), all sharing the same CSRDataset.
// ============================================================================

size_t MultiOrderNetwork::count_once(size_t path_size, size_t order) {
  max_order_ = order;
  matrix0_->clear();
  matrices_.clear();
  matrices_.reserve(order);
  for (int k = 1; k <= order; ++k) {
      matrices_.emplace_back(new TransitionMatrix(dataset_, k));
  }
  size_t counter = 0;
  std::vector<Frame> stack;
  stack.reserve(path_size);
  std::vector<std::pair<int, int>> path;
  path.reserve(path_size);

  int u, v, t;
  size_t idx0, idx1, idx;
  std::vector<int>::iterator it0, it1, it;
  const size_t PSTACKLISTSIZE = 1024;
  int ic = 0;
  uint64_t packed_stack;

  for (size_t k = 0; k < dataset_->n_edges_; ++k) {
    stack.clear();
    u = dataset_->src_[k];
    v = dataset_->dst_[k];
    t = dataset_->T_[k];
    stack.push_back({u, t, k + 1, k});
    size_t ord_ub = std::min(order-1, stack.size());

  DOWN:
    while (stack.size() < path_size) { // the depth is less than path_size
      Frame &f = stack.back();
      if (f.idx >= f.idx1) { // current node has no more child
        // goto BACKTRACK;
        break;
      } else { // Otherwise, go one step deeper
        v = dataset_->dst_[f.idx];
        auto lb_idx = dataset_->lb_[f.idx];
        auto ub_idx = dataset_->ub_[f.idx];
        if (lb_idx >= ub_idx) { // v is a leaf
          stack.push_back(
              {v, f.t + 1, static_cast<size_t>(ub_idx), static_cast<size_t>(lb_idx)});
        } else {
          stack.push_back({v, dataset_->T_[lb_idx], static_cast<size_t>(ub_idx),
                           static_cast<size_t>(lb_idx)});
        }
      }
    }
    // if (counter % 100'000 == 1) {
    //   std::cout << counter << std::endl;
    // }
    // std::cout << counter << ": ";
    // print_stack(stack);
    ++counter;
    if (stack.size() > 100) {
      return 2;
    }
    // packed_stack = pack_fstack(stack);
    // ++nodes_counts_[stack[0].u];
    // ++(matrix0_->nodes_counts_[stack[0].u]);
    ord_ub = std::min(order, stack.size())-1;
    matrix0_->counts(stack);
    for (size_t j = 0; j < ord_ub; ++j) {
      matrices_[j]->counts(stack, 0);
    }
    if (stack.size() > order) {
      matrices_[order-1]->counts_path(stack);
    }
  
  BACKTRACK:
    stack.pop_back();
    while (stack.size() > 0) {
      Frame &f = stack.back();
      if (++f.idx < f.idx1) { // Next node available
        goto DOWN;
      } else {
        stack.pop_back();
      }
    }
  }
  
  return counter;
}

double MultiOrderNetwork::compute_score(){
  bayesian_sc.clear();
  double sc = 0.0;
  sc = matrix0_->compute_logprob();
  bayesian_sc.push_back(sc);

  for (size_t j = 0; j < matrices_.size(); ++j) {
    double log_ml = matrices_[j]->compute_transition_probability();
    bayesian_sc.push_back(log_ml);
    sc += log_ml;
  }

  return sc;
}

double MultiOrderNetwork::sweep(){
  size_t current_order = matrices_.size();
  // std::cout << "Current Order: " << current_order << std::endl;
  if (current_order == 1) {
    for (auto& [k, v]: matrices_[0]->hash_matrix_) {
      matrix0_->counts_n(k,v.count);
    }
    double sc1 = matrix0_->compute_logprob();
    // matrices_.pop_back();
    // bayesian_sc.pop_back();
    // bayesian_sc[0] = sc1;
    std::cout << 0 << ": " << sc1 << std::endl;
    return sc1;
  }

  if (current_order < 1) {
    std::cout << "Current Order is 1" << std::endl;
    return 0.0;
  }

  for (auto& [k,v]: matrices_[current_order-1]->hash_matrix_) {
    matrices_[current_order-2]->counts_n(k, v.count);
  }
  double sc1 = matrices_[current_order-2]->compute_transition_probability();
  matrices_.pop_back();
  bayesian_sc.pop_back();
  bayesian_sc[current_order-1] = sc1;

  double sc = std::accumulate(bayesian_sc.begin(), bayesian_sc.end(), 0.0);
  std::cout << current_order-1 << ": " << sc << std::endl;
  return sc;
}

int MultiOrderNetwork::current_order(){
  return matrices_.size();
}

double MultiOrderNetwork::score() {
  double sc = std::accumulate(bayesian_sc.begin(), bayesian_sc.end(), 0.0);
  return sc;
}
void MultiOrderNetwork::clear_all(){
  matrix0_->clear();
  matrices_.clear();
}

void MultiOrderNetwork::build_matrix(size_t path_size) {
  //   size_t path_size = static_cast<size_t>(ord_ + 1);

  size_t counter = 0;
  std::vector<Frame> stack;
  stack.reserve(path_size);
  std::vector<std::pair<int, int>> path;
  path.reserve(path_size);

  int u, v, t;
  size_t idx0, idx1, idx;
  std::vector<int>::iterator it0, it1, it;
  const size_t PSTACKLISTSIZE = 1024;
  int ic = 0;
  uint64_t packed_stack;

  for (size_t k = 0; k < dataset_->n_edges_; ++k) {
    stack.clear();
    u = dataset_->src_[k];
    v = dataset_->dst_[k];
    t = dataset_->T_[k];
    stack.push_back({u, t, k + 1, k});

  DOWN:
    while (stack.size() < path_size) { // the depth is less than path_size
      Frame &f = stack.back();
      if (f.idx >= f.idx1) { // current node has no more child
        // goto BACKTRACK;
        break;
      } else { // Otherwise, go one step deeper
        v = dataset_->dst_[f.idx];
        auto lb_idx = dataset_->lb_[f.idx];
        auto ub_idx = dataset_->ub_[f.idx];
        if (lb_idx >= ub_idx) { // v is a leaf
          stack.push_back(
              {v, f.t + 1, static_cast<size_t>(ub_idx), static_cast<size_t>(lb_idx)});
        } else {
          stack.push_back({v, dataset_->T_[lb_idx], static_cast<size_t>(ub_idx),
                           static_cast<size_t>(lb_idx)});
        }
      }
    }
    if (counter % 100'000 == 1) {
      std::cout << counter << std::endl;
    }
    ++counter;
    
    // packed_stack = pack_fstack(stack);
    // ++nodes_counts_[stack[0].u];
    // ++(matrix0_->nodes_counts_[stack[0].u]);
    matrix0_->counts(stack);
    for (size_t j = 0; j < max_order_-1; ++j) {
      matrices_[j]->counts(stack, 0);
    }
    matrices_[max_order_-1]->counts_path(stack);

  BACKTRACK:
    stack.pop_back();
    while (stack.size() > 0) {
      Frame &f = stack.back();
      if (++f.idx < f.idx1) { // Next node available
        goto DOWN;
      } else {
        stack.pop_back();
      }
    }
  }
}

void MultiOrderNetwork::compute_probability() {
  // uint64_t total = std::accumulate(matrix0_->nodes_counts_.begin(), matrix0_->nodes_counts_.end(), 0);
  bayesian_sc[0] = matrix0_->compute_logprob();

  for (size_t j = 0; j < max_order_; ++j) {
    double log_ml = matrices_[j]->compute_transition_probability();
    bayesian_sc[j+1] = log_ml;
  }

}

double MultiOrderNetwork::compute_loglikelihood(size_t path_size) {
  size_t ord = matrices_.size();
  std::vector<Frame> stack;
  stack.reserve(path_size);
  std::vector<std::pair<int, int>> path;
  path.reserve(path_size);

  int u, v, t;
  size_t idx0, idx1, idx;
  std::vector<int>::iterator it0, it1, it;
  const size_t PSTACKLISTSIZE = 1024;
  int ic = 0;
  uint64_t packed_stack;
  std::vector<size_t> packed_stack_lst;
  packed_stack_lst.reserve(PSTACKLISTSIZE);

  double ll = 0.0;

  for (size_t k = 0; k < dataset_->n_edges_; ++k) {
    stack.clear();
    u = dataset_->src_[k];
    v = dataset_->dst_[k];
    t = dataset_->T_[k];
    stack.push_back({u, t, k + 1, k});
    size_t ord_ub = std::min(ord, stack.size()-1);

  DOWN:
    while (stack.size() < path_size) { // the depth is less than path_size
      Frame &f = stack.back();
      if (f.idx >= f.idx1) { // current node has no more child
        // goto BACKTRACK;
        break;
      } else { // Otherwise, go one step deeper
        v = dataset_->dst_[f.idx];
        auto lb_idx = dataset_->lb_[f.idx];
        auto ub_idx = dataset_->ub_[f.idx];
        if (lb_idx >= ub_idx) { // v is a leaf
          stack.push_back(
              {v, f.t + 1, static_cast<size_t>(ub_idx), static_cast<size_t>(lb_idx)});
        } else {
          stack.push_back({v, dataset_->T_[lb_idx], static_cast<size_t>(ub_idx),
                           static_cast<size_t>(lb_idx)});
        }
      }
    }

  // packed_stack = pack_fstack(stack);
  // ll += matrix0_->nodes_log_prob_[stack[0].u];
  ll += matrix0_->loglikelihood(stack);
  ord_ub = std::min(ord, stack.size())-1;
  for (size_t j = 0; j < ord_ub; ++j) {
    // ll += matrices_[j]->log_probability(packed_stack);
    ll += matrices_[j]->loglikelihood(stack);
  }
  if (stack.size() > ord) {
    ll += matrices_[ord-1]->loglikelihood_path(stack);
  }
  // for (size_t j = 1; j < path_size-ord; ++j) {
  //   // ll += matrices_[ord-1]->log_probability(packed_stack, static_cast<size_t>(j));
  //   ll += matrices_[ord-1]->loglikelihood_path(stack);
  // }

  BACKTRACK:
    stack.pop_back();
    while (stack.size() > 0) {
      Frame &f = stack.back();
      if (++f.idx < f.idx1) { // Next node available
        goto DOWN;
      } else {
        stack.pop_back();
      }
    }
  }

  return ll;
}

void MultiOrderNetwork::degrees_of_freedom(int order) {
  dof.clear();
  dof_acc.clear();
  dof.resize(order+1);
  dof_acc.resize(order+1);
  std::fill(dof.begin(), dof.end(), 0.0);
  std::fill(dof_acc.begin(), dof_acc.end(), 0.0);

  dof[0] = static_cast<double>(dataset_->num_nodes()-1);
  SpMatR A(dataset_->A_csr);
  A.makeCompressed();
  A.coeffs().setOnes();


  SpMatR Ak = A;
  for (int k = 1; k <= order; ++k) {
    Ak.makeCompressed();
    const double paths = std::accumulate(Ak.valuePtr(), Ak.valuePtr() + Ak.nonZeros(), 0.0);
    const int* p = Ak.outerIndexPtr();
    uint64_t nonzero_rows = 0;
    for (Eigen::Index i = 0; i < Ak.rows(); ++i) nonzero_rows += uint64_t(p[i + 1] > p[i]);
    dof[k] = paths - static_cast<double>(nonzero_rows);

    // long long free_params = 0;
    // for (Eigen::Index i = 0; i < Ak.rows(); ++i) {
    //   const int r = p[i + 1] - p[i];   // nnz in row i
    //   if (r > 0) free_params += r - 1;
    // }
    // dof[k] = static_cast<double>(free_params);
    if (k < order) Ak = Ak * A;
  }

  std::partial_sum(dof.begin(), dof.end(), dof_acc.begin());

}
