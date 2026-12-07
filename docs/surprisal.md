# Surprisal

Updated: 2026-12-07

## Smoothing Over Populations for Users with Sparse History

p = 0 from train counts -> infinite surprisal

Need a way to get a finite surprisal for novel events. Smoothing function choice
is effectively a knob for how "loud" a novelty is.

Smoothing approaches:
* Additive (Laplace, Lidstone/add-k)
    - Add pseudocount k to every count: k / (N + kV)
    - Heavy-handed for large V
* Good-Turing
    - Re-estimate counts from "frequency of frequencies": c^* = (c+1)N_{c+1}/N_c
    - Total unseen mass = N_1/N (fraction of singletons)
* Jelinek-Mercer
    - Fixed mixture: (1-λ)⬝p_ML(w|h) + λ⬝p_lower(w)
    - Hard floor: λ⬝p_lower(w)
    - Notation consistent with Zhai & Lafferty 2004
* Dirichlet prior
    - (c(h,w) + μ⬝p_lower(w))/(c(h)+μ)
    - Same as JM, but λ depends on how often you saw context
* Witten-Bell
    - Trust in context scales with how many distinct continuations it has
    - More mass for contexts that keep producing new things
* Katz backoff
    - Use discounted higher-order estimate if seen, otherwise back off to a lower order
    - Lower-order estimate times a normalizer
* Absolute discounting
    - Subtract a fixed D from every nonzero count, then redistribute
    - Redistributed mass times lower order
* Kneser-Ney (modified)
    - Absolute discounting, but the lower order distribution counts how many contexts a word follows, not raw frequency
    - Best empirical performance for n-grams

## Smoothing Methods

Notation as in Zhai & Lafferty, ACM 2004.

p_{ml}(w|d): unsmoothed maximum likelihood estimate of seen word w in document d
p_s(w|d): smoothed likelihood for seen words
α_d⬝p(w|C): likelihood for unseen words

* Jelinek-Mercer:       p_s(w|d) = (1-λ)⬝p_{ml}(w|d) + λ⬝p(w|C)
    * α_d = λ
* Dirichlet:            p_s(w|d) = (c(w;d) + μ⬝p(w|C))/(|d|+μ)
    * α_d = μ/(|d|+μ)
* Absolute discount:    p_s(w|d) = max(c(w;d)-δ,0)/|d| + (δ|d|_u)/(|d|)⬝p(w|C)
    * α_d = δ|d|_u/|d|

p(w|C): collection language model
|d|: total count of words in document d
|d|_u: count of distinct words in document d
