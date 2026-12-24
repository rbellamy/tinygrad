; Local arithmetic obligations for alignment.patch and alignment.py.
; The first two queries ask for counterexamples. The last three are controls.
(set-logic QF_LIA)
(declare-const c Bool)
(declare-const a Int)
(declare-const b Int)
(declare-const d Int)
(define-fun start () Int (+ (ite c a b) d))
(define-fun aligned ((v Int) (w Int)) Bool (= (mod v w) 0))
(define-fun fails ((w Int)) Bool
  (and (aligned a w) (aligned b w) (aligned d w) (not (aligned start w))))

; 1. All width options in the new branch of this coalescer.
(push)
(assert (or (fails 2) (fails 4) (fails 8)))
(check-sat)
(pop)

; 2. For every iteration and lane of choose(), both addresses are in range.
; The input has 8*n elements. The output has 4*n. Int arithmetic models indices
; before lowering. Bound n so these element offsets fit signed int32.
(declare-const n Int)
(declare-const r Int)
(declare-const j Int)
(define-fun base () Int (ite (< r (div n 2)) (* 4 r) (* 4 (- (* 2 n) 1 r))))
(define-fun src () Int (+ base j))
(define-fun dst () Int (+ (* 4 r) j))
(push)
(assert (and (<= 1 n) (<= n 268435455) (<= 0 r) (< r n) (<= 0 j) (< j 4)))
(assert (not (and (aligned base 4) (<= 0 src) (< src (* 8 n)) (<= 0 dst) (< dst (* 4 n)))))
(check-sat)
(pop)

; 3. Losing the second branch premise breaks the conclusion.
(push)
(assert (and (not c) (= a 0) (= b 1) (= d 0) (not (aligned start 4))))
(check-sat)
(pop)

; 4. A displacement of one also breaks the conclusion.
(push)
(assert (and (= a 0) (= b 4) (= d 1) (not (aligned start 4))))
(check-sat)
(pop)

; 5. A four-aligned scalar start can be legal while the last lane escapes.
(push)
(assert (and (= a 4) (= b 4) (= d 0) (aligned start 4) (<= 0 start) (< start 5) (>= (+ start 3) 5)))
(check-sat)
(pop)
