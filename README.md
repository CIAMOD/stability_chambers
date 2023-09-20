# Stability Chambers Analysis in Parabolic Bundle Moduli Spaces

![hyperplane_arrangement](https://github.com/CIAMOD/CIAMOD/raw/master/hyperplanes_arrangement.png)

The geometry of parabolic bundle moduli spaces depends non-trivially on the selected parabolic weights and bundle degrees for its construction. Pairs of these parameters are grouped into stability chambers, where the moduli do not vary and can be represented as regions of a hypercube. Some chambers are also related by transformations identifying their moduli spaces. The objective is to estimate the number of distinct parabolic moduli spaces and to study their birational geometry using computer-assisted techniques.

## Methodology
In summary, [Boden, Hu '94] and [Alfaya, Gómez '21] provide a description of the stability chambers of the parabolic moduli and a classification of the isomorphisms that exist between moduli from different chambers. This allows for reducing the problem of classifying isomorphism classes of the moduli to a computational geometric study of the aforementioned stability chambers. The combinatorial complexity of their structure makes a complete manual classification difficult, so it is proposed to combine it with a computational approach to the problem. Both the number of chambers and the number of chambers modulo isomorphism relations of moduli will be studied. As a first approximation, sampling and mapping techniques of the chambers are planned to be used to obtain lower bounds on the number of available chambers and the number of non-isomorphic spaces. Subsequently, these bounds will be refined using SLAM-type robot guidance algorithms, LiDAR-based computer vision algorithms, and algorithms based on adaptive networks like SOM, NeuralGAs, or Hopfield. Parallelly, a combinatorial study of the structure of the chambers will be conducted, also assisted by computational techniques, to find upper bounds that allow for approximating, or ideally, exactly determining the number of distinct moduli in low rank and proposing a conjecture on their asymptotic growth. In this regard, collaboration is also planned with Santiago Canales (ICAI).

## Getting Started

### Prerequisites

- Python >= 3.7
- PyTorch >= 1.9.0
- NumPy

### Installation

1. Clone the repository
   ```sh
   git clone https://github.com/your_username/AI_for_Math_Development.git
   ```
2. Install the required packages
   ```sh
   pip install -r requirements.txt
   ```
## Usage

Instructions on how to run the software or code will be updated soon.

## License

This project is licensed under the GNU GPLv3 License - see the [LICENSE.md](LICENSE.md) file in each repository for details.

## Acknowledgments

Special thanks to everyone who contributed to the project:

- David Alfaya Sánchez (PI), Department of Applied Mathematics, ICAI, IIT
- Javier Rodrigo Hitos, Department of Applied Mathematics, ICAI
- Luis Ángel Calvo Pascual, Department of Quantitative Methods, ICADE
- Anitha Srinivasan, Department of Quantitative Methods, ICADE
- José Portela González, Department of Quantitative Methods, ICADE, IIT
- Jaime Pizarroso Gonzalo, Department of Telematics and Computing, ICAI
- Tomás Luis Gómez de Quiroga, Institute of Mathematical Sciences, UAM-UCM-UC3M-CSIC
- Daniel Sánchez Sánchez, Student of the Degree in Mathematical Engineering and Artificial Intelligence, ICAI
- Alejandro García Martínez de Guinea, Student of the Degree in Mathematical Engineering and Artificial Intelligence, ICAI
- Sergio Herreros Pérez, Student of the Degree in Mathematical Engineering and Artificial Intelligence, ICAI

Citation placeholders will be filled as research progresses.
