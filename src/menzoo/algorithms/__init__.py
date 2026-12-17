"""Optimization algorithms grouped by taxonomy.

Every family lives in its own package
(``menzoo.algorithms.<taxonomy>.<abbrev>``) holding an
``<Algorithm>OperatorMixin``(in `` operators.py``) plus one module per
variant, with the original implementation in ``__init__.py``. This module
assembles the public registry:

*``ALGORITHMS`` maps every full class name (``"GreyWolfOptimizer"``) to
  its optimizer; short acronyms are not used.
*``GROUPS`` maps each taxonomy (``"swarm"``) to its primary classes.
*``get_optimizer(name)`` resolves a class name."""

from __future__ import annotations

import difflib
import fnmatch
import importlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cmenpy as cm

__all__ = [
    "ALGORITHMS",
    "GROUPS",
    "OptimizerInfo",
    "describe_optimizer",
    "find_optimizers",
    "get_optimizer",
]

# (taxonomy, package, acronym, primary class, variant classes,
#  display name, note).``note`` is "" | "paper-derived" | "renamed".
_FAMILIES: list[tuple[str, str, str, str, list[str], str, str]] = [
    (
        "evolutionary",
        "cro",
        "CRO",
        "CoralReefsOptimization",
        [
            "CoralReefsOptimization",
            "OppositionBasedCoralReefsOptimization",
        ],
        "Coral Reefs Optimization",
        "",
    ),
    (
        "evolutionary",
        "de",
        "DE",
        "DifferentialEvolution",
        [
            "DifferentialEvolution",
            "AdaptiveDifferentialEvolution",
            "SelfAdaptiveDifferentialEvolution",
            "SuccessHistoryAdaptiveDifferentialEvolution",
            "LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution",
            "SelfAdaptivePopulationDifferentialEvolution",
        ],
        "Differential Evolution",
        "",
    ),
    (
        "evolutionary",
        "ep",
        "EP",
        "EvolutionaryProgramming",
        [
            "EvolutionaryProgramming",
            "LevyFlightEvolutionaryProgramming",
        ],
        "Evolutionary Programming",
        "",
    ),
    (
        "evolutionary",
        "es",
        "ES",
        "EvolutionStrategies",
        [
            "EvolutionStrategies",
            "LevyFlightEvolutionStrategies",
        ],
        "Evolution Strategies",
        "",
    ),
    (
        "evolutionary",
        "fpa",
        "FPA",
        "FlowerPollinationAlgorithm",
        [
            "FlowerPollinationAlgorithm",
        ],
        "Flower Pollination Algorithm",
        "",
    ),
    (
        "evolutionary",
        "ga",
        "GA",
        "GeneticAlgorithm",
        [
            "GeneticAlgorithm",
            "SinglePointMutationGeneticAlgorithm",
            "MultiPointMutationGeneticAlgorithm",
            "EliteSinglePointMutationGeneticAlgorithm",
            "EliteMultiPointMutationGeneticAlgorithm",
        ],
        "Genetic Algorithm",
        "",
    ),
    (
        "evolutionary",
        "ma",
        "MA",
        "MemeticAlgorithm",
        [
            "MemeticAlgorithm",
        ],
        "Memetic Algorithm",
        "",
    ),
    (
        "evolutionary",
        "dsa",
        "DSA",
        "DifferentialSearchAlgorithm",
        [
            "DifferentialSearchAlgorithm",
        ],
        "Differential Search Algorithm",
        "paper-derived",
    ),
    (
        "music",
        "hs",
        "HS",
        "HarmonySearch",
        [
            "HarmonySearch",
            "DevelopedHarmonySearch",
        ],
        "Harmony Search",
        "",
    ),
    (
        "sota",
        "imode",
        "IMODE",
        "ImprovedMultiOperatorDifferentialEvolution",
        [
            "ImprovedMultiOperatorDifferentialEvolution",
        ],
        "Improved Multi Operator Differential Evolution",
        "",
    ),
    (
        "sota",
        "lshadecnepsin",
        "LSHADEcnEpSin",
        "EnsembleSinusoidalDifferentialCovarianceMatrixAdaptation",
        [
            "EnsembleSinusoidalDifferentialCovarianceMatrixAdaptation",
        ],
        "Ensemble Sinusoidal Differential Covariance Matrix Adaptation",
        "",
    ),
    (
        "system",
        "aeo",
        "AEO",
        "ArtificialEcosystemBasedOptimization",
        [
            "ArtificialEcosystemBasedOptimization",
            "AugmentedArtificialEcosystemBasedOptimization",
            "ImprovedArtificialEcosystemBasedOptimization",
            "EnhancedArtificialEcosystemBasedOptimization",
            "ModifiedArtificialEcosystemBasedOptimization",
        ],
        "Artificial Ecosystem Based Optimization",
        "",
    ),
    (
        "system",
        "gco",
        "GCO",
        "GerminalCenterOptimization",
        [
            "GerminalCenterOptimization",
            "DevelopedGerminalCenterOptimization",
        ],
        "Germinal Center Optimization",
        "",
    ),
    (
        "system",
        "wca",
        "WCA",
        "WaterCycleAlgorithm",
        [
            "WaterCycleAlgorithm",
        ],
        "Water Cycle Algorithm",
        "",
    ),
    (
        "mathematics",
        "aoa",
        "AOA",
        "ArithmeticOptimizationAlgorithm",
        [
            "ArithmeticOptimizationAlgorithm",
        ],
        "Arithmetic Optimization Algorithm",
        "",
    ),
    (
        "mathematics",
        "cem",
        "CEM",
        "CrossEntropyMethod",
        [
            "CrossEntropyMethod",
        ],
        "Cross-Entropy Method",
        "",
    ),
    (
        "mathematics",
        "cgo",
        "CGO",
        "ChaosGameOptimization",
        [
            "ChaosGameOptimization",
        ],
        "Chaos Game Optimization",
        "",
    ),
    (
        "mathematics",
        "circlesa",
        "CircleSA",
        "CircleSearchAlgorithm",
        [
            "CircleSearchAlgorithm",
        ],
        "Circle Search Algorithm",
        "renamed",
    ),
    (
        "mathematics",
        "gbo",
        "GBO",
        "GradientBasedOptimizer",
        [
            "GradientBasedOptimizer",
        ],
        "Gradient-Based Optimizer",
        "",
    ),
    (
        "mathematics",
        "gs",
        "GS",
        "GridSearch",
        [
            "GridSearch",
        ],
        "Grid Search",
        "paper-derived",
    ),
    (
        "mathematics",
        "hc",
        "HC",
        "HillClimbing",
        [
            "HillClimbing",
            "SwarmHillClimbing",
        ],
        "Hill Climbing",
        "",
    ),
    (
        "mathematics",
        "info",
        "INFO",
        "WeightedMeanOfVectors",
        [
            "WeightedMeanOfVectors",
        ],
        "weIghted meaN oF vectOrs",
        "",
    ),
    (
        "mathematics",
        "pss",
        "PSS",
        "ParetoLikeSequentialSampling",
        [
            "ParetoLikeSequentialSampling",
        ],
        "Pareto-like Sequential Sampling",
        "",
    ),
    (
        "mathematics",
        "rs",
        "RS",
        "RandomSearch",
        [
            "RandomSearch",
        ],
        "Random Search",
        "paper-derived",
    ),
    (
        "mathematics",
        "run",
        "RUN",
        "RungeKuttaOptimizer",
        [
            "RungeKuttaOptimizer",
        ],
        "Runge Kutta Optimizer",
        "",
    ),
    (
        "mathematics",
        "sca",
        "SCA",
        "SineCosineAlgorithm",
        [
            "SineCosineAlgorithm",
            "DevelopedSineCosineAlgorithm",
        ],
        "Sine Cosine Algorithm",
        "",
    ),
    (
        "mathematics",
        "ts",
        "TS",
        "TabuSearch",
        [
            "TabuSearch",
        ],
        "Tabu Search",
        "paper-derived",
    ),
    (
        "physics",
        "archoa",
        "ArchOA",
        "ArchimedesOptimizationAlgorithm",
        [
            "ArchimedesOptimizationAlgorithm",
        ],
        "Archimedes Optimization Algorithm",
        "",
    ),
    (
        "physics",
        "aso",
        "ASO",
        "AtomSearchOptimization",
        [
            "AtomSearchOptimization",
        ],
        "Atom Search Optimization",
        "",
    ),
    (
        "physics",
        "efo",
        "EFO",
        "ElectromagneticFieldOptimization",
        [
            "ElectromagneticFieldOptimization",
            "DevelopedElectromagneticFieldOptimization",
        ],
        "Electromagnetic Field Optimization",
        "",
    ),
    (
        "physics",
        "eo",
        "EO",
        "EquilibriumOptimizer",
        [
            "EquilibriumOptimizer",
            "ModifiedEquilibriumOptimizer",
            "AdaptiveEquilibriumOptimizer",
        ],
        "Equilibrium Optimizer",
        "",
    ),
    (
        "physics",
        "eso",
        "ESO",
        "ElectricalStormOptimization",
        [
            "ElectricalStormOptimization",
        ],
        "Electrical Storm Optimization",
        "",
    ),
    (
        "physics",
        "hgso",
        "HGSO",
        "HenryGasSolubilityOptimization",
        [
            "HenryGasSolubilityOptimization",
        ],
        "Henry Gas Solubility Optimization",
        "",
    ),
    (
        "physics",
        "mvo",
        "MVO",
        "MultiVerseOptimizer",
        [
            "MultiVerseOptimizer",
            "DevelopedMultiVerseOptimizer",
        ],
        "Multi-Verse Optimizer",
        "",
    ),
    (
        "physics",
        "nro",
        "NRO",
        "NuclearReactionOptimization",
        [
            "NuclearReactionOptimization",
        ],
        "Nuclear Reaction Optimization",
        "",
    ),
    (
        "physics",
        "sa",
        "SA",
        "SimulatedAnnealing",
        [
            "SimulatedAnnealing",
            "GaussianSimulatedAnnealing",
            "SwarmSimulatedAnnealing",
        ],
        "Simulated Annealing",
        "",
    ),
    (
        "physics",
        "two",
        "TWO",
        "TugOfWarOptimization",
        [
            "TugOfWarOptimization",
            "OppositionBasedTugOfWarOptimization",
            "LevyFlightTugOfWarOptimization",
            "EnhancedTugOfWarOptimization",
        ],
        "Tug of War Optimization",
        "",
    ),
    (
        "physics",
        "wdo",
        "WDO",
        "WindDrivenOptimization",
        [
            "WindDrivenOptimization",
        ],
        "Wind-Driven Optimization",
        "",
    ),
    (
        "bio",
        "bbo",
        "BBO",
        "BiogeographyBasedOptimization",
        [
            "BiogeographyBasedOptimization",
            "DevelopedBiogeographyBasedOptimization",
        ],
        "Biogeography Based Optimization",
        "",
    ),
    (
        "bio",
        "bmo",
        "BMO",
        "BarnaclesMatingOptimizer",
        [
            "BarnaclesMatingOptimizer",
        ],
        "Barnacles Mating Optimizer",
        "",
    ),
    (
        "bio",
        "eoa",
        "EOA",
        "EarthwormOptimisationAlgorithm",
        [
            "EarthwormOptimisationAlgorithm",
        ],
        "Earthworm Optimisation Algorithm",
        "",
    ),
    (
        "bio",
        "iwo",
        "IWO",
        "InvasiveWeedOptimization",
        [
            "InvasiveWeedOptimization",
        ],
        "Invasive Weed Optimization",
        "",
    ),
    (
        "bio",
        "sbo",
        "SBO",
        "SatinBowerbirdOptimizer",
        [
            "SatinBowerbirdOptimizer",
            "DevelopedSatinBowerbirdOptimizer",
        ],
        "Satin Bowerbird Optimizer",
        "",
    ),
    (
        "bio",
        "sma",
        "SMA",
        "SlimeMouldAlgorithm",
        [
            "SlimeMouldAlgorithm",
            "DevelopedSlimeMouldAlgorithm",
        ],
        "Slime Mould Algorithm",
        "",
    ),
    (
        "bio",
        "soa",
        "SOA",
        "SeagullOptimizationAlgorithm",
        [
            "SeagullOptimizationAlgorithm",
            "DevelopedSeagullOptimizationAlgorithm",
        ],
        "Seagull Optimization Algorithm",
        "",
    ),
    (
        "bio",
        "sos",
        "SOS",
        "SymbioticOrganismsSearch",
        [
            "SymbioticOrganismsSearch",
        ],
        "Symbiotic Organisms Search",
        "",
    ),
    (
        "bio",
        "tsa",
        "TSA",
        "TunicateSwarmAlgorithm",
        [
            "TunicateSwarmAlgorithm",
        ],
        "Tunicate Swarm Algorithm",
        "",
    ),
    (
        "bio",
        "vcs",
        "VCS",
        "VirusColonySearch",
        [
            "VirusColonySearch",
            "DevelopedVirusColonySearch",
        ],
        "Virus Colony Search",
        "",
    ),
    (
        "bio",
        "who",
        "WHO",
        "WildebeestHerdOptimization",
        [
            "WildebeestHerdOptimization",
        ],
        "Wildebeest Herd Optimization",
        "",
    ),
    (
        "human",
        "aft",
        "AFT",
        "AliBabaAndTheFortyThieves",
        [
            "AliBabaAndTheFortyThieves",
        ],
        "Ali Baba and the Forty Thieves",
        "",
    ),
    (
        "human",
        "bro",
        "BRO",
        "BattleRoyaleOptimization",
        [
            "BattleRoyaleOptimization",
            "DevelopedBattleRoyaleOptimization",
        ],
        "Battle Royale Optimization",
        "",
    ),
    (
        "human",
        "bso",
        "BSO",
        "BrainStormOptimization",
        [
            "BrainStormOptimization",
            "ImprovedBrainStormOptimization",
        ],
        "Brain Storm Optimization",
        "",
    ),
    (
        "human",
        "ca",
        "CA",
        "CultureAlgorithm",
        [
            "CultureAlgorithm",
        ],
        "Culture Algorithm",
        "",
    ),
    (
        "human",
        "cddo",
        "CDDO",
        "ChildDrawingDevelopmentOptimization",
        [
            "ChildDrawingDevelopmentOptimization",
        ],
        "Child Drawing Development Optimization",
        "",
    ),
    (
        "human",
        "chio",
        "CHIO",
        "CoronavirusHerdImmunityOptimization",
        [
            "CoronavirusHerdImmunityOptimization",
            "DevelopedCoronavirusHerdImmunityOptimization",
        ],
        "Coronavirus Herd Immunity Optimization",
        "",
    ),
    (
        "human",
        "fbio",
        "FBIO",
        "ForensicBasedInvestigationOptimization",
        [
            "ForensicBasedInvestigationOptimization",
            "DevelopedForensicBasedInvestigationOptimization",
        ],
        "Forensic-Based Investigation Optimization",
        "",
    ),
    (
        "human",
        "gska",
        "GSKA",
        "GainingSharingKnowledgeBasedAlgorithm",
        [
            "GainingSharingKnowledgeBasedAlgorithm",
            "DevelopedGainingSharingKnowledgeBasedAlgorithm",
        ],
        "Gaining-Sharing Knowledge-Based Algorithm",
        "",
    ),
    (
        "human",
        "ica",
        "ICA",
        "ImperialistCompetitiveAlgorithm",
        [
            "ImperialistCompetitiveAlgorithm",
        ],
        "Imperialist Competitive Algorithm",
        "",
    ),
    (
        "human",
        "lco",
        "LCO",
        "LifeChoiceBasedOptimization",
        [
            "LifeChoiceBasedOptimization",
            "DevelopedLifeChoiceBasedOptimization",
            "ImprovedLifeChoiceBasedOptimization",
        ],
        "Life Choice-based Optimization",
        "",
    ),
    (
        "human",
        "qsa",
        "QSA",
        "QueuingSearchAlgorithm",
        [
            "QueuingSearchAlgorithm",
            "DevelopedQueuingSearchAlgorithm",
            "OppositionBasedQueuingSearchAlgorithm",
            "LevyFlightQueuingSearchAlgorithm",
            "ImprovedQueuingSearchAlgorithm",
        ],
        "Queuing Search Algorithm",
        "",
    ),
    (
        "human",
        "saro",
        "SARO",
        "SearchAndRescueOptimization",
        [
            "SearchAndRescueOptimization",
            "DevelopedSearchAndRescueOptimization",
        ],
        "Search and Rescue Optimization",
        "",
    ),
    (
        "human",
        "spbo",
        "SPBO",
        "StudentPsychologyBasedOptimization",
        [
            "StudentPsychologyBasedOptimization",
            "DevelopedStudentPsychologyBasedOptimization",
        ],
        "Student Psychology-Based Optimization",
        "",
    ),
    (
        "human",
        "ssdo",
        "SSDO",
        "SocialSkiDriverOptimization",
        [
            "SocialSkiDriverOptimization",
        ],
        "Social Ski Driver Optimization",
        "",
    ),
    (
        "human",
        "tlo",
        "TLO",
        "TeachingLearningBasedOptimization",
        [
            "TeachingLearningBasedOptimization",
            "ElitistTeachingLearningBasedOptimization",
            "ImprovedTeachingLearningBasedOptimization",
        ],
        "Teaching-Learning-Based Optimization",
        "",
    ),
    (
        "swarm",
        "abc",
        "ABC",
        "ArtificialBeeColony",
        [
            "ArtificialBeeColony",
        ],
        "Artificial Bee Colony",
        "",
    ),
    (
        "swarm",
        "acor",
        "ACOR",
        "ContinuousAntColonyOptimization",
        [
            "ContinuousAntColonyOptimization",
        ],
        "Continuous Ant Colony Optimization",
        "",
    ),
    (
        "swarm",
        "agto",
        "AGTO",
        "ArtificialGorillaTroopsOptimization",
        [
            "ArtificialGorillaTroopsOptimization",
        ],
        "Artificial Gorilla Troops Optimization",
        "",
    ),
    (
        "swarm",
        "alo",
        "ALO",
        "AntLionOptimizer",
        [
            "AntLionOptimizer",
            "DevelopedAntLionOptimizer",
        ],
        "Ant Lion Optimizer",
        "",
    ),
    (
        "swarm",
        "ao",
        "AO",
        "AquilaOptimizer",
        [
            "AquilaOptimizer",
            "AdaptiveAquilaOptimizer",
        ],
        "Aquila Optimizer",
        "",
    ),
    (
        "swarm",
        "aro",
        "ARO",
        "ArtificialRabbitsOptimization",
        [
            "ArtificialRabbitsOptimization",
        ],
        "Artificial Rabbits Optimization",
        "",
    ),
    (
        "swarm",
        "avoa",
        "AVOA",
        "AfricanVulturesOptimizationAlgorithm",
        [
            "AfricanVulturesOptimizationAlgorithm",
        ],
        "African Vultures Optimization Algorithm",
        "",
    ),
    (
        "swarm",
        "ba",
        "BA",
        "BatAlgorithm",
        [
            "BatAlgorithm",
            "AdaptiveBatAlgorithm",
            "ModifiedBatAlgorithm",
        ],
        "Bat Algorithm",
        "",
    ),
    (
        "swarm",
        "beesa",
        "BeesA",
        "BeesAlgorithm",
        [
            "BeesAlgorithm",
            "ProbabilisticBeesAlgorithm",
        ],
        "Bees Algorithm",
        "",
    ),
    (
        "swarm",
        "bes",
        "BES",
        "BaldEagleSearch",
        [
            "BaldEagleSearch",
        ],
        "Bald Eagle Search",
        "",
    ),
    (
        "swarm",
        "bfo",
        "BFO",
        "BacterialForagingOptimization",
        [
            "BacterialForagingOptimization",
            "AdaptiveBacterialForagingOptimization",
        ],
        "Bacterial Foraging Optimization",
        "",
    ),
    (
        "swarm",
        "bsa",
        "BSA",
        "BirdSwarmAlgorithm",
        [
            "BirdSwarmAlgorithm",
        ],
        "Bird Swarm Algorithm",
        "",
    ),
    (
        "swarm",
        "coa",
        "COA",
        "CoyoteOptimizationAlgorithm",
        [
            "CoyoteOptimizationAlgorithm",
        ],
        "Coyote Optimization Algorithm",
        "",
    ),
    (
        "swarm",
        "csa",
        "CSA",
        "CuckooSearchAlgorithm",
        [
            "CuckooSearchAlgorithm",
        ],
        "Cuckoo Search Algorithm",
        "",
    ),
    (
        "swarm",
        "cso",
        "CSO",
        "CatSwarmOptimization",
        [
            "CatSwarmOptimization",
        ],
        "Cat Swarm Optimization",
        "",
    ),
    (
        "swarm",
        "dmoa",
        "DMOA",
        "DwarfMongooseOptimizationAlgorithm",
        [
            "DwarfMongooseOptimizationAlgorithm",
            "DevelopedDwarfMongooseOptimizationAlgorithm",
        ],
        "Dwarf Mongoose Optimization Algorithm",
        "",
    ),
    (
        "swarm",
        "do",
        "DO",
        "DragonflyOptimization",
        [
            "DragonflyOptimization",
        ],
        "Dragonfly Optimization",
        "",
    ),
    (
        "swarm",
        "eho",
        "EHO",
        "ElephantHerdingOptimization",
        [
            "ElephantHerdingOptimization",
        ],
        "Elephant Herding Optimization",
        "",
    ),
    (
        "swarm",
        "epc",
        "EPC",
        "EmperorPenguinsColony",
        [
            "EmperorPenguinsColony",
        ],
        "Emperor Penguins Colony",
        "",
    ),
    (
        "swarm",
        "fa",
        "FA",
        "FireworksAlgorithm",
        [
            "FireworksAlgorithm",
        ],
        "Fireworks Algorithm",
        "",
    ),
    (
        "swarm",
        "fdo",
        "FDO",
        "FitnessDependentOptimizer",
        [
            "FitnessDependentOptimizer",
        ],
        "Fitness-Dependent Optimizer",
        "",
    ),
    (
        "swarm",
        "ffa",
        "FFA",
        "FireflyAlgorithm",
        [
            "FireflyAlgorithm",
        ],
        "Firefly Algorithm",
        "",
    ),
    (
        "swarm",
        "fho",
        "FHO",
        "FireHawkOptimization",
        [
            "FireHawkOptimization",
        ],
        "Fire Hawk Optimization",
        "",
    ),
    (
        "swarm",
        "foa",
        "FOA",
        "FruitFlyOptimizationAlgorithm",
        [
            "FruitFlyOptimizationAlgorithm",
            "DevelopedFruitFlyOptimizationAlgorithm",
            "WhaleFruitFlyOptimizationAlgorithm",
        ],
        "Fruit Fly Optimization Algorithm",
        "",
    ),
    (
        "swarm",
        "goa",
        "GOA",
        "GrasshopperOptimisationAlgorithm",
        [
            "GrasshopperOptimisationAlgorithm",
        ],
        "Grasshopper Optimisation Algorithm",
        "",
    ),
    (
        "swarm",
        "gwo",
        "GWO",
        "GreyWolfOptimizer",
        [
            "GreyWolfOptimizer",
            "RandomWalkGreyWolfOptimizer",
            "HybridGreyWolfWhaleOptimization",
            "ImprovedGreyWolfOptimizer",
            "ChaoticGreyWolfOptimizer",
            "FuzzyGreyWolfOptimizer",
            "IncrementalGreyWolfOptimizer",
            "ExpandedGreyWolfOptimizer",
            "DiversityEnhancedGreyWolfOptimizer",
            "ImprovedOppositionBasedLearningGreyWolfOptimizer",
            "OppositionBasedLearningGreyWolfOptimizer",
            "EfficientRobustGreyWolfOptimizer",
            "CauchyGaussianGreyWolfOptimizer",
        ],
        "Grey Wolf Optimizer",
        "",
    ),
    (
        "swarm",
        "hba",
        "HBA",
        "HoneyBadgerAlgorithm",
        [
            "HoneyBadgerAlgorithm",
        ],
        "Honey Badger Algorithm",
        "",
    ),
    (
        "swarm",
        "hgs",
        "HGS",
        "HungerGamesSearch",
        [
            "HungerGamesSearch",
        ],
        "Hunger Games Search",
        "",
    ),
    (
        "swarm",
        "hho",
        "HHO",
        "HarrisHawksOptimization",
        [
            "HarrisHawksOptimization",
        ],
        "Harris Hawks Optimization",
        "",
    ),
    (
        "swarm",
        "hhoa",
        "HHOA",
        "HorseHerdOptimizationAlgorithm",
        [
            "HorseHerdOptimizationAlgorithm",
        ],
        "Horse Herd Optimization Algorithm",
        "paper-derived",
    ),
    (
        "swarm",
        "ja",
        "JA",
        "JayaAlgorithm",
        [
            "JayaAlgorithm",
            "DevelopedJayaAlgorithm",
            "LevyFlightJayaAlgorithm",
        ],
        "Jaya Algorithm",
        "",
    ),
    (
        "swarm",
        "mfo",
        "MFO",
        "MothFlameOptimization",
        [
            "MothFlameOptimization",
            "DevelopedMothFlameOptimization",
        ],
        "Moth-Flame Optimization",
        "",
    ),
    (
        "swarm",
        "mpa",
        "MPA",
        "MarinePredatorsAlgorithm",
        [
            "MarinePredatorsAlgorithm",
        ],
        "Marine Predators Algorithm",
        "",
    ),
    (
        "swarm",
        "mrfo",
        "MRFO",
        "MantaRayForagingOptimization",
        [
            "MantaRayForagingOptimization",
        ],
        "Manta Ray Foraging Optimization",
        "",
    ),
    (
        "swarm",
        "msa",
        "MSA",
        "MothSearchAlgorithm",
        [
            "MothSearchAlgorithm",
        ],
        "Moth Search Algorithm",
        "",
    ),
    (
        "swarm",
        "nmra",
        "NMRA",
        "NakedMoleRatAlgorithm",
        [
            "NakedMoleRatAlgorithm",
            "ImprovedNakedMoleRatAlgorithm",
        ],
        "Naked Mole-Rat Algorithm",
        "",
    ),
    (
        "swarm",
        "pfa",
        "PFA",
        "PathfinderAlgorithm",
        [
            "PathfinderAlgorithm",
        ],
        "Pathfinder Algorithm",
        "",
    ),
    (
        "swarm",
        "pso",
        "PSO",
        "ParticleSwarmOptimization",
        [
            "ParticleSwarmOptimization",
            "PhasorParticleSwarmOptimization",
            "HierarchicalParticleSwarmOptimizationTimeVaryingAccelerationCoefficients",
            "ChaosParticleSwarmOptimization",
            "ComprehensiveLearningParticleSwarmOptimization",
        ],
        "Particle Swarm Optimization",
        "",
    ),
    (
        "swarm",
        "scso",
        "SCSO",
        "SandCatSwarmOptimization",
        [
            "SandCatSwarmOptimization",
        ],
        "Sand Cat Swarm Optimization",
        "",
    ),
    (
        "swarm",
        "sfo",
        "SFO",
        "SailfishOptimizer",
        [
            "SailfishOptimizer",
            "ImprovedSailfishOptimizer",
        ],
        "Sailfish Optimizer",
        "",
    ),
    (
        "swarm",
        "sho",
        "SHO",
        "SpottedHyenaOptimizer",
        [
            "SpottedHyenaOptimizer",
        ],
        "Spotted Hyena Optimizer",
        "",
    ),
    (
        "swarm",
        "slo",
        "SLO",
        "SeaLionOptimizationAlgorithm",
        [
            "SeaLionOptimizationAlgorithm",
            "ImprovedSeaLionOptimizationAlgorithm",
            "ModifiedSeaLionOptimizationAlgorithm",
        ],
        "Sea Lion Optimization Algorithm",
        "",
    ),
    (
        "swarm",
        "smo",
        "SMO",
        "SpiderMonkeyOptimization",
        [
            "SpiderMonkeyOptimization",
        ],
        "Spider Monkey Optimization",
        "",
    ),
    (
        "swarm",
        "squirrelsa",
        "SquirrelSA",
        "SquirrelSearchAlgorithm",
        [
            "SquirrelSearchAlgorithm",
        ],
        "Squirrel Search Algorithm",
        "",
    ),
    (
        "swarm",
        "srsr",
        "SRSR",
        "SwarmRoboticsSearchAndRescue",
        [
            "SwarmRoboticsSearchAndRescue",
        ],
        "Swarm Robotics Search and Rescue",
        "",
    ),
    (
        "swarm",
        "ssa",
        "SSA",
        "SparrowSearchAlgorithm",
        [
            "SparrowSearchAlgorithm",
            "DevelopedSparrowSearchAlgorithm",
        ],
        "Sparrow Search Algorithm",
        "",
    ),
    (
        "swarm",
        "sso",
        "SSO",
        "SalpSwarmOptimization",
        [
            "SalpSwarmOptimization",
        ],
        "Salp Swarm Optimization",
        "",
    ),
    (
        "swarm",
        "sspidera",
        "SSpiderA",
        "SocialSpiderAlgorithm",
        [
            "SocialSpiderAlgorithm",
        ],
        "Social Spider Algorithm",
        "",
    ),
    (
        "swarm",
        "sspidero",
        "SSpiderO",
        "SocialSpiderOptimization",
        [
            "SocialSpiderOptimization",
        ],
        "Social Spider Optimization",
        "",
    ),
    (
        "swarm",
        "tso",
        "TSO",
        "TunaSwarmOptimization",
        [
            "TunaSwarmOptimization",
        ],
        "Tuna Swarm Optimization",
        "",
    ),
    (
        "swarm",
        "woa",
        "WOA",
        "WhaleOptimizationAlgorithm",
        [
            "WhaleOptimizationAlgorithm",
            "HybridImprovedWhaleOptimizationAlgorithm",
        ],
        "Whale Optimization Algorithm",
        "",
    ),
    (
        "swarm",
        "aco",
        "ACO",
        "AntColonyOptimization",
        [
            "AntColonyOptimization",
        ],
        "Ant Colony Optimization",
        "paper-derived",
    ),
    (
        "swarm",
        "pio",
        "PIO",
        "PigeonInspiredOptimization",
        [
            "PigeonInspiredOptimization",
        ],
        "Pigeon-Inspired Optimization",
        "paper-derived",
    ),
    (
        "swarm",
        "egwo",
        "EGWO",
        "EnhancedGreyWolfOptimizer",
        [
            "EnhancedGreyWolfOptimizer",
        ],
        "Enhanced Grey Wolf Optimizer",
        "paper-derived",
    ),
    (
        "swarm",
        "wog",
        "WOG",
        "HybridWhaleGreyWolfOptimization",
        [
            "HybridWhaleGreyWolfOptimization",
        ],
        "Hybrid Whale Grey Wolf Optimization",
        "paper-derived",
    ),
    (
        "quantum",
        "qiga",
        "QIGA",
        "QuantumInspiredGeneticAlgorithm",
        [
            "QuantumInspiredGeneticAlgorithm",
        ],
        "Quantum Inspired Genetic Algorithm",
        "paper-derived",
    ),
    (
        "quantum",
        "qga",
        "QGA",
        "QuantumGeneticAlgorithm",
        [
            "QuantumGeneticAlgorithm",
        ],
        "Quantum Genetic Algorithm",
        "paper-derived",
    ),
    (
        "quantum",
        "qpso",
        "QPSO",
        "QuantumBehavedParticleSwarmOptimization",
        [
            "QuantumBehavedParticleSwarmOptimization",
        ],
        "Quantum-behaved Particle Swarm Optimization",
        "paper-derived",
    ),
    (
        "quantum",
        "qgwo",
        "QGWO",
        "QuantumInspiredGreyWolfOptimizer",
        [
            "QuantumInspiredGreyWolfOptimizer",
        ],
        "Quantum Inspired Grey Wolf Optimizer",
        "paper-derived",
    ),
]


@dataclass(frozen=True, slots=True)
class OptimizerInfo:
    """Catalogue metadata for one registered optimizer.

    Attributes:
        name: Full optimizer class name.
        model: Registered ``cmenpy`` template model.
        taxonomy: Taxonomy group name (e.g. ``"swarm"``).
        package: Family package name (e.g. ``"gwo"``).
        acronym: Literature acronym for cross-reference.
        family: Human-readable family name.
        is_primary: Whether this is the primary family implementation.
        note: Catalogue note (``""``, ``"paper-derived"``, or ``"renamed"``).
    """

    name: str
    model: cm.TemplateOptimizerModel
    taxonomy: str
    package: str
    acronym: str
    family: str
    is_primary: bool
    note: str


ALGORITHMS: dict[str, cm.TemplateOptimizerModel] = {}
GROUPS: dict[str, list[str]] = {}
_REGISTRY: dict[str, OptimizerInfo] = {}
_ALIASES: dict[str, str] = {}
for _taxonomy, _package, _acronym, _primary, _variants, _name, _note in _FAMILIES:
    _ALIASES[_acronym] = _primary
    for _name_cls in _variants:
        _mod = importlib.import_module(f"menzoo.algorithms.{_taxonomy}.{_package}")
        _model = getattr(_mod, _name_cls)
        ALGORITHMS[_name_cls] = _model
        _REGISTRY[_name_cls] = OptimizerInfo(
            name=_name_cls,
            model=_model,
            taxonomy=_taxonomy,
            package=_package,
            acronym=_acronym,
            family=_name,
            is_primary=_name_cls == _primary,
            note=_note,
        )
    GROUPS.setdefault(_taxonomy, []).append(_primary)


def _normalize_str_filter(value: str | Iterable[str]) -> set[str]:
    if isinstance(value, str):
        return {value.lower()}
    return {item.lower() for item in value}


def get_optimizer(name: str, ignore_case: bool = False) -> cm.TemplateOptimizerModel:
    """Return the optimizer registered under ``name`` or its family acronym.

    Args:
        name: Full optimizer class name (e.g. ``"GreyWolfOptimizer"``) or
            family acronym (e.g. ``"GWO"``, ``"PSO"``).
        ignore_case: Match ``name`` case-insensitively when exact lookup misses.

    Returns:
        The matching ``TemplateOptimizerModel``.

    Raises:
        KeyError: If no registered optimizer or alias matches ``name``
            (includes close matches when available).
    """
    if name in ALGORITHMS:
        return ALGORITHMS[name]
    if name in _ALIASES:
        return ALGORITHMS[_ALIASES[name]]
    if ignore_case:
        lowered = name.lower()
        for key, model in ALGORITHMS.items():
            if key.lower() == lowered:
                return model
        for alias, target in _ALIASES.items():
            if alias.lower() == lowered:
                return ALGORITHMS[target]
    candidates = [*ALGORITHMS, *_ALIASES]
    suggestions = difflib.get_close_matches(name, candidates, n=3, cutoff=0.6)
    hint = f" Did you mean: {', '.join(map(repr, suggestions))}?" if suggestions else ""
    raise KeyError(f"Unknown optimizer: {name!r}.{hint}")


def describe_optimizer(name: str, ignore_case: bool = False) -> OptimizerInfo:
    """Return catalogue metadata for the optimizer registered under ``name``.

    Args:
        name: Full optimizer class name.
        ignore_case: Match ``name`` case-insensitively when exact lookup misses.

    Returns:
        The [`OptimizerInfo`][menzoo.algorithms.OptimizerInfo] record for ``name``.

    Raises:
        KeyError: If no registered optimizer matches ``name``.
    """
    model = get_optimizer(name, ignore_case=ignore_case)
    return _REGISTRY[model.model_class.__name__]


def find_optimizers(
    pattern: str | None = None,
    taxonomy: str | Iterable[str] | None = None,
    family: str | Iterable[str] | None = None,
    primary_only: bool = False,
    note: str | None = None,
    where: Callable[[cm.TemplateOptimizerModel], bool] | None = None,
) -> dict[str, cm.TemplateOptimizerModel]:
    """Filter registered optimizers by name pattern, taxonomy, family, or predicate.

    All provided filters are combined with logical ``AND``.

    Args:
        pattern: Case-insensitive substring or glob pattern (``*``, ``?``)
            matched against the full class name.
        taxonomy: Taxonomy name or iterable of taxonomy names (e.g. ``"swarm"``).
        family: Family package, acronym, or display name (or iterable of them),
            matched case-insensitively.
        primary_only: If ``True``, return only primary family implementations.
        note: Filter by catalogue note (``""``, ``"paper-derived"``, or
            ``"renamed"``).
        where: Optional predicate receiving each ``TemplateOptimizerModel``.

    Returns:
        Dictionary mapping matching class names to their models.

    Raises:
        ValueError: If ``taxonomy`` contains an unknown taxonomy name.
    """
    tax_filter: set[str] | None = None
    if taxonomy is not None:
        raw_taxes = [taxonomy] if isinstance(taxonomy, str) else list(taxonomy)
        unknown = [t for t in raw_taxes if t not in GROUPS]
        if unknown:
            raise ValueError(
                f"Unknown taxonomy: {', '.join(map(repr, unknown))}. "
                f"Expected one of: {', '.join(sorted(GROUPS))}."
            )
        tax_filter = set(raw_taxes)

    fam_filter = _normalize_str_filter(family) if family is not None else None
    pat_lower = pattern.lower() if pattern is not None else None
    is_glob = pat_lower is not None and ("*" in pat_lower or "?" in pat_lower)

    matches: dict[str, cm.TemplateOptimizerModel] = {}
    for info in _REGISTRY.values():
        if tax_filter is not None and info.taxonomy not in tax_filter:
            continue
        if fam_filter is not None and not (
            info.package.lower() in fam_filter
            or info.acronym.lower() in fam_filter
            or info.family.lower() in fam_filter
        ):
            continue
        if primary_only and not info.is_primary:
            continue
        if note is not None and info.note != note:
            continue
        if pat_lower is not None:
            name_lower = info.name.lower()
            if is_glob:
                if not fnmatch.fnmatchcase(name_lower, pat_lower):
                    continue
            elif pat_lower not in name_lower:
                continue
        if where is not None and not where(info.model):
            continue
        matches[info.name] = info.model
    return matches
