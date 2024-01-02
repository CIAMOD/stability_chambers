# Stability Chamber Analysis
## 1. Definitions
- $X$: irreducible smooth complex projective curve.
- $g$: genus of $X$.
    - Number of holes in $X$.
    - $g \in \mathbb{Z}_{\ge 0}$.
- $ξ$: line bundle on $X$.
    - Vector bundle of rank 1 and degree $d$.
    - $d \in \mathbb{Z}_{\ge 0}$.
- $D$: effective divisor on $X$. 
    - Set of marked points, $D = \{x_1, \dots, x_n\}$
    - $|D| = n \in \mathbb{N}$
    - $x_i$ acts as an index. For all we care, $x_i \equiv 1 \le x \le n$.
- $\alpha$: rank r generic full flag system of weights. 
    - $\alpha \in \mathbb{M}_{nr}, 0 \le \alpha_{xi} \lt 1$
- $\bar n$: admissible matrix
    - $\bar n \in \mathbb{M}_{nr}, \bar n_{xi} \in \{0, 1\}$
    - $\sum_{i=1}^r \bar n_{xi} = r', \space\space \forall x, \space\space 0 \lt r' \lt r$
- $\mathcal{N}$: set of admissible $\bar n$
    - $S = |\mathcal{N}|$
    - (Optional) Make this a tensor somehow.
- $M(r, \alpha, d, \bar n) = \Bigl\lfloor \frac{r'd+r'\sum_{xi}\alpha_{xi} - r\sum_{xi}n_{xi}\alpha_{xi}}{r} \Bigl\rfloor \in \mathbb{N}$
- $\overline{M}$: identifier vector
    - Fixing $r$, $n$ and $d$, and choosing an ordering for all admisible $\bar n$ we can calculate the identifier vector of $\alpha$ as follows:
    - $(M(r, \alpha, d, \bar n))_{\bar n \in \mathcal{N}} \in \mathbb{Z}^{S}$
    - (Optional) Make this a tensor.

## 2. Theorems

> **Corollary 10.2.** Let $\alpha$ and $\alpha'$ be rank $r$ systems of weights such that <ins>for every admissible</ins> $\bar n$, $M(r, \alpha, d, \bar n) = M(r, \alpha', d, \bar n)$ then $\alpha$ and $\alpha'$ belong to the same stability chamber.

> **Proposition 10.3.** There is a finite number of stability chambers in ∆.

## 3. Calculations and Ideas

### 3.1. Number of admissible $\bar n$
- Lets calculate the number of admissible $\bar n$ for a given $r$ and $n$, $S(r, n)$.

$$S(r, n) = \sum_{r'=1}^{r-1} \binom{r}{r'}^{n}$$

### 3.2. Possible tensorization of $\mathcal{N}$
- One way to tensorize $\mathcal{N}$ could be:
    - Separate $\mathcal{N}$ into $r-1$ tensors, one for each $r'$.
    - Each tensor would be an ($n$+2)-order tensor, $T_{r'} : \mathbb{Z}_2^{ r \choose r'} \times \mathbb{Z}_2^{ r \choose r'} \times \dots \times \mathbb{Z}_2^{ r \choose r'} \times \mathbb{Z}_2^{n} \times \mathbb{Z}_2^{r}$

### 3.3. Integer types to increase speed
- Since the upper bound for $M(r, d) = \frac{(r-1)d}{r} + (r-1)|D|$, we can use np.int32 as the dtype, since it can hold up to $2^{31}-1 = 2,147,483,647$.

### 3.4. Planes with r=2
- For $r=2$, the size of the identifier vector is $S = |M| = 2^{n}$.
- Each of the terms of M is of the following form:

$$\frac{d \pm \epsilon_1 \pm \epsilon_2 \pm \dots \pm \epsilon_n}{2}$$
- These give raise to $2^{n}$ different planes that separate different integer regions (the chambers):

$$\frac{d \pm \epsilon_1 \pm \epsilon_2 \pm \dots \pm \epsilon_n}{2} = k$$

$$\epsilon_n = \pm \epsilon_1 \pm \epsilon_2 \pm \dots \pm \epsilon_{n-1} \pm (2k-d)$$

$$\epsilon_n = \pm \epsilon_1 \pm \epsilon_2 \pm \dots \pm \epsilon_{n-1} + k'$$

- Since $\epsilon_i \in (0, 1)$, we know that $\sum \pm \epsilon_i \in (-a, b)$, being $a$ and $b$ the number of $-$ and $+$ signs respectively.

- In order for the plane to cut the hypercube, we need $k' \in K=\{1-b, 2-b, \dots, a\}$.

- So we have $k = \{c \in K \space | \space \frac{c+d}{2} \in \mathbb{Z}\}$.

### 3.5. Planes for all n, r

- All planes are of the following form:
$$\sum_{x} \sum_{i=1}^{r-1} (r' - r n_{xi}) \epsilon_{xi} = kr - r'd = k' \quad k,k' \in \mathbb{Z}$$


- Exact way to get all planes:

    1. For all possible $r'$:
        1. For all possible admissible $\bar n$ with $r'$:
            - The normal vector of the plane is $\vec{n} = [(r' - r \bar n_{xi})] \quad \forall x, i \gt 1$.
            - The intercepts are all $k$ such that $\frac{k'+r'd}{r} \in \mathbb{Z}$,
                - where $k' \in [1-(nr'(r-1)-b), b(r-r')]$.
                - where $b = \sum_{xi} \bar n_{xi}$.

- https://mathoverflow.net/questions/349547/division-of-space-by-hyper-planes

- Bounds assuming $\epsilon_{xi} \in [0, 1]$

    $$\sum_{x} \sum_{i=1}^{r-1} (r' - r n_{xi}) \epsilon_{xi} \in \Bigl[-b(r-r'), ar'\Bigl]$$

    - where $b = \sum_{x} \sum_{i=1}^{r-1} \bar n_{xi}$.
    - where $a = n(r-1) - b$.

    $$n(r'-1) \le b \le nr'$$

    - The length of the interval is:

    $$ar' + b(r-r') = (n(r-1) - b)r' + b(r-r') = n(r-1)r' - br' + br - br' = $$

    $$= n(r-1)r' + b(r-2r') = L$$

    - Since the odd symetry limits $r' \le \frac{r}{2}$, we have:

    $$L \le n(r-1)\frac{r}{2} + n(r-1)(r-2) = n(r-1)\frac{3r-4}{2}$$

    - Or in terms of $r'$ to be more precise:

    $$L \le n(r-1)r' + nr'(r-2r') = nr'(2(r-r')-1) = L_{max}(r')$$

    - Similarly:


    $$L \ge n(r-1) $$

    - Or in terms of $r'$ to be more precise:

    $$L \ge n(r-1)r' + n(r'-1)(r-2r') = L_{min}(r')$$

    - So we have:

    $$L_{min}(r') = n(r-1)r' + n(r'-1)(r-2r')$$

    $$L_{max}(r') = nr'(2(r-r')-1)$$

    - This gives us the bounds for $k'$. But since we have that $k = \frac{k'+r'd}{r}$, we can get the bounds for the number of valid $k$, i.e, the number of possible interceps, $I(r')$:

    $$I_{min}(r') = \Bigl\lfloor \frac{L_{min}(r')-2}{r} \Bigl\rfloor$$

    $$I_{max}(r') = \Bigl\lfloor \frac{L_{max}(r')-2}{r} \Bigl\rfloor +1$$

    - We remove the first and last term of the interval since the epsilons are in $(0, 1)$, divide by $r$, since the number of terms that are divisible by $r$ in an interval of size $N$ is $\frac{N}{r}$, and add 1 to account for the zero in the max case, since is the only number that is divisible by $r$ always.


## 4. Code

### 4.1. Analysis of $S(r, n)$

We calculate S for fixed values of $r$ and $n$ and see how it grows. This helps us to get an idea of the order of magnitude of the number of admissible $\bar n$ we are dealing with.

<h4 style="text-align: center;padding-top:10px;"><b>Fixing n</b></h4>
<img src="../images/log_S_fixed_n_1.png" width="80%" style="display: block; margin: 0 auto">
<img src="../images/log_S_fixed_n_5.png" width="80%" style="display: block; margin: 0 auto">
<img src="../images/log_S_fixed_n_10.png" width="80%" style="display: block; margin: 0 auto">

<h4 style="text-align: center;padding-top:10px;"><b>Fixing r</b></h4>
<img src="../images/log_S_fixed_r_1.png" width="80%" style="display: block; margin: 0 auto">
<img src="../images/log_S_fixed_r_5.png" width="80%" style="display: block; margin: 0 auto">
<img src="../images/log_S_fixed_r_10.png" width="80%" style="display: block; margin: 0 auto">

<h4 style="text-align: center;padding-top:10px;"><b>Contour plot</b></h4>
<img src="../images/log_S_3d_10_10.png" width="80%" style="display: block; margin: 0 auto">

### 4.2. Bombed Chambers with n=2, r=2

<img src="../images/bombed_chamber_2d.png" width="80%" style="display: block; margin: 0 auto">

### 4.3. Bombed Chambers with n=3, r=2

<img src="../images/bombed_chamber_3d.png" width="80%" style="display: block; margin: 0 auto">


### 4.4. Bombed Chambers with n=4, r=2 (4d projection, 57 chambers?)

### 4.5. Growth of Number of Chambers with r=cte, n increasing

### 4.6. Growth of Number of Chambers with n=cte, r increasing

### 4.7. Time and Memory Analysis of Min Chambers

- garbage collector every alpha chunk
max_n, max_r = 5, 5
n_alphas, alpha_chunks, max_N_chunk_size = 2000, 2, 10000

Total Time = 75.41s
Max Memory = 4GB (Increasing)

- garbage collector every N chunk
max_n, max_r = 5, 5
n_alphas, alpha_chunks, max_N_chunk_size = 2000, 2, 10000

Total Time = 83.46s
Max Memory = 4,3GB (Increasing)

- fill 0 in N chunks
max_n, max_r = 5, 5
n_alphas, alpha_chunks, max_N_chunk_size = 2000, 2, 10000

Total Time = 231.69s
Max Memory = 4,3GB (Only 5,4 and 5,5, the rest stable at 1GB)



