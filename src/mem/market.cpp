#include "mem/market.h"

#include <algorithm>

namespace vx::mem {

const char* tier_name(Tier t) {
  switch (t) {
    case Tier::Vram: return "VRAM";
    case Tier::Ram: return "RAM";
    case Tier::Ssd: return "SSD";
  }
  return "?";
}

bool StaticMarket::bid(const Bid& b) {
  if (sealed_) return admitted_.count(b.item) > 0;  // fixed placement: nothing new after start-up (S1)
  pending_.push_back(b);
  return true;                // collected; the answer is given by seal()
}

void StaticMarket::seal() {
  std::vector<size_t> idx(pending_.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
    const Bid &x = pending_[a], &y = pending_[b];
    if (x.per_byte() != y.per_byte()) return x.per_byte() > y.per_byte();
    if (x.item.kind != y.item.kind) return static_cast<int>(x.item.kind) < static_cast<int>(y.item.kind);
    if (x.item.kind == ItemKind::Expert && x.item.id != y.item.id) return x.item.id < y.item.id;
    if (x.item.layer != y.item.layer) return x.item.layer < y.item.layer;
    return x.item.id < y.item.id;
  });
  order_.clear();
  admitted_.clear();
  used_ = 0;
  rent_ = 0;
  for (size_t i : idx) {
    const Bid& b = pending_[i];
    if (used_ + b.bytes > cap_) continue;  // a smaller item further down may still fit
    Placement p;
    p.item = b.item;
    p.tier = tier_;
    p.state = State::Ready;
    p.gen = 1;
    p.slot = used_;
    admitted_.emplace(b.item, p);
    used_ += b.bytes;
    order_.push_back(b);
    rent_ = b.per_byte();
  }
  if (order_.size() == pending_.size()) rent_ = 0;  // everything fits: room is free
  sealed_ = true;
}

State StaticMarket::state(const Item& it) const {
  const auto f = admitted_.find(it);
  if (f == admitted_.end()) return State::Absent;
  return f->second.leases ? State::Leased : f->second.state;
}

Acquire StaticMarket::acquire(const Item& it, uint32_t epoch, Lease* out) {
  auto f = admitted_.find(it);
  if (f == admitted_.end()) return Acquire::Absent;
  Placement& p = f->second;
  ++p.leases;
  epoch_leases_[epoch].emplace_back(it, p.gen);
  if (out) *out = {it, p.tier, p.gen, p.slot, epoch};
  return Acquire::Ok;
}

void StaticMarket::release(const Lease& l) {
  auto f = admitted_.find(l.item);
  if (f == admitted_.end() || f->second.gen != l.gen || f->second.leases == 0) return;
  --f->second.leases;
  auto e = epoch_leases_.find(l.epoch);
  if (e == epoch_leases_.end()) return;
  auto& v = e->second;
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i].first == l.item && v[i].second == l.gen) {
      v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
  if (v.empty()) epoch_leases_.erase(e);
}

void StaticMarket::release_epoch(uint32_t epoch) {
  const auto e = epoch_leases_.find(epoch);
  if (e == epoch_leases_.end()) return;
  for (const auto& [it, gen] : e->second) {
    auto f = admitted_.find(it);
    if (f != admitted_.end() && f->second.gen == gen && f->second.leases > 0) --f->second.leases;
  }
  epoch_leases_.erase(e);
}

}  // namespace vx::mem
