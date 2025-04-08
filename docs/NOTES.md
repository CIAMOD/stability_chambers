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
- $M(r, \alpha, d, \bar n) = \Bigl\lfloor \frac{r'd+r'\sum_{xi}\alpha_{xi} - r\sum_{xi}n_{xi}\alpha_{xi}}{r} \Bigl\rfloor \in \mathbb{Z}$
- $\overline{M}$: identifier vector
    - Fixing $r$, $n$ and $d$, and choosing an ordering for all admisible $\bar n$ we can calculate the identifier vector of $\alpha$ as follows:
    - $(M(r, \alpha, d, \bar n))_{\bar n \in \mathcal{N}} \in \mathbb{Z}^{S}$
    - (Optional) Make this a tensor.

## 1.1 Basic Transformations

- $\mathcal{H}_{H}(\alpha)$: Hecke transform
    - $H$:  vector of length $n$ with elements $h_x \in \{0, 1, \dots, r-1\}$.
    - $\mathcal{H}_{H}(\alpha)_j(x) = \begin{cases} \alpha_{j+h_x}(x)-\alpha_{1+h_x}(x), & \text{if}\ j+h_x \le r \\ 1+\alpha_{j+h_x}(x)-\alpha_{1+h_x}(x), & \text{if}\ j+h_x \gt r  \end{cases}$
    - $d = d-\sum_{x=1}^n h_x  \mod r$

- $\Sigma_{\sigma}(\alpha)$: permutation
    - $\sigma$: permutation of the set $\{1, 2, \dots, n\}$.
    - $\Sigma_{\sigma}(\alpha_{xj}) = \alpha_{\sigma(x)j}$
    - $d = d \mod r$

- $D^-(\alpha)$: Dualization
    - $D^-(\alpha(x)_i) = 1-\alpha(x)_{r-i-1}$
    - $d = -d \mod r$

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


### 4. Isomorphisms and Automorphisms

- los vértices de cada componente deberían tener el mismo número de automorfismos.
- todos los vertices tienen el mismo numero de automorphisms (y conocociendo los de uno podemos sacar los de todos)


### 5. Intercept Upper Bound Formula

#### $r'=1$
$$S_u = r'\binom{r}{r' + 1}$$

#### $r'=2$
$$S_u = r' \cdot \binom{r}{r' + 1} + \sum_{s = \left\lfloor \frac{r - r'}{r'} \right\rfloor + 1}^{r - r'} (r - r' - s + 1) \cdot \left(s r' - (r - r')\right)$$

#### $r'=3$
$$S_u = r' \cdot \binom{r}{r' + 1} + \\
\sum_{s_1 = \left\lfloor \frac{r - r'}{r'} \right\rfloor + 1}^{r - r'} \sum_{s_2 = \left\lfloor \frac{r - r'}{r'} \right\rfloor + 1}^{r - r' - s_1} (r - r' - s_1 - s_2 + 1) \cdot \left((s_1 + s_2) r' - 2(r - r')\right) + \\$$
$$\sum_{s_1 = \left\lfloor \frac{r - r'}{r'} \right\rfloor + 1}^{r - r'} \sum_{s_2 = 0}^{\min\left(r - r' - s_1, \left\lfloor \frac{r - r'}{r'} \right\rfloor\right)} (r - r' - s_1 - s_2 + 1) \cdot \left(s_1 r' - (r - r')\right)+$$
$$\sum_{s_1 = 0}^{\left\lfloor \frac{r - r'}{r'} \right\rfloor} \sum_{s_2 = \left\lfloor \frac{2r - (2 + s_1)r'}{r'} \right\rfloor + 1}^{r - r' - s_1} (r - r' - s_1 - s_2 + 1) \cdot \left((s_1 + s_2) r' - 2(r - r')\right)$$

### 6. Intercept Upper Bound Polynomials

#### $r'=1$
$$S_u = \frac{r}{2}(r-1)$$

#### $r'=2$
$$S_u=\begin{cases}
\frac{r}{8}(3r^2-8r+4) & \text{if } r=2i \\
\frac{r}{8}(3r^2-8r+5) & \text{if } r=2i+1
\end{cases}$$

#### $r'=3$
$$S_u=\begin{cases}
\frac{r}{108}(17r^3-90r^2+135r-54) & \text{if } r=3i \\
\frac{r}{108}(17r^3-90r^2+147r-74) & \text{if } r=3i+1 \\
\frac{r}{108}(17r^3-90r^2+147r-70) & \text{if } r=3i+2
\end{cases}$$

#### $r'=4$
$$S_u=\begin{cases}
\frac{r}{1536}(71r^4-632r^3+1888r^2-2176r+768) & \text{if } r=4i \\
\frac{r}{1536}(71r^4-632r^3+1966r^2-2512r+1107) & \text{if } r=4i+1 \\
\frac{r}{1536}(71r^4-632r^3+1960r^2-2464r+1008) & \text{if } r=4i+2 \\
\frac{r}{1536}(71r^4-632r^3+1966r^2-2464r+1011) & \text{if } r=4i+3
\end{cases}$$

### General Equation for # of Intersecting Planes
$$
W_{n,r,r'} = \frac{{\binom{r}{r'}^{(n-1)}}}{r} \left( n \cdot S(r,r') - \binom{r}{r'} \cdot \gcd(r,r') \right)
$$

### Equation for $S_{r,r'}$

#### $r'=\frac{r}{2}$

$$
\sum_{k=0}^{r-r'-1} \sum_{l=0}^{r'-1} 2^{r-(k+l)-2} \binom{k+l}{k}
$$