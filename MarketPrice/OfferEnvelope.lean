import Lean

set_option warningAsError true

namespace MarketPrice.OfferEnvelope

structure Band where
  price : Int
  volume : Nat

def includedVolume (limit : Int) (band : Band) : Nat :=
  if band.price ≤ limit then band.volume else 0

def offeredAt (limit : Int) : List Band → Nat
  | [] => 0
  | band :: rest => includedVolume limit band + offeredAt limit rest

theorem includedVolume_monotone (band : Band) (low high : Int) (h : low ≤ high) :
    includedVolume low band ≤ includedVolume high band := by
  by_cases present : band.price ≤ low
  · have same : band.price ≤ high := Int.le_trans present h
    simp [includedVolume, present, same]
  · simp [includedVolume, present]

theorem offeredAt_monotone (bands : List Band) (low high : Int) (h : low ≤ high) :
    offeredAt low bands ≤ offeredAt high bands := by
  induction bands with
  | nil => exact Nat.le_refl 0
  | cons band rest ih =>
    exact Nat.add_le_add (includedVolume_monotone band low high h) ih

abbrev UnitOffers := Nat × List Band

def cumulativeSupply (limit : Int) : List UnitOffers → Nat
  | [] => 0
  | unit :: rest =>
    min unit.1 (offeredAt limit unit.2) + cumulativeSupply limit rest

/-- Capacity clipping preserves the monotone threshold test for each unit and each stack. -/
theorem cumulativeSupply_monotone (units : List UnitOffers) (low high : Int)
    (ordered : low ≤ high) : cumulativeSupply low units ≤ cumulativeSupply high units := by
  induction units with
  | nil => exact Nat.le_refl 0
  | cons unit rest ih =>
    have lower := Nat.min_le_right unit.1 (offeredAt low unit.2)
    have cap := Nat.min_le_left unit.1 (offeredAt low unit.2)
    exact Nat.add_le_add
      (Nat.le_min_of_le_of_le cap (Nat.le_trans lower (offeredAt_monotone unit.2 low high ordered))) ih

theorem adequate_at_higher_threshold (units : List UnitOffers) (low high : Int) (required : Nat)
    (ordered : low ≤ high) (adequate : required ≤ cumulativeSupply low units) :
    required ≤ cumulativeSupply high units :=
  Nat.le_trans adequate (cumulativeSupply_monotone units low high ordered)

#print axioms cumulativeSupply_monotone
#print axioms adequate_at_higher_threshold

end MarketPrice.OfferEnvelope
