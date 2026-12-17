# Algorithms

The collection implements **206 optimizers** in **123 families**,
grouped by the MEALPY taxonomy. Every algorithm lives in its own package
(`menzoo.algorithms.<taxonomy>.<abbrev>/`) with an
`<Algorithm>OperatorMixin` (`operators.py`), the original in
`__init__.py`, and one variant per file. Optimizers are addressed by
**full class name**; the Acronym column is only a cross-reference
to the literature (`*` marks paper-derived additions).

```python
import menzoo as mz

gwo = mz.get_optimizer("GreyWolfOptimizer")  # or mz.GreyWolfOptimizer
rw = mz.get_optimizer("RandomWalkGreyWolfOptimizer")
swarm_gwo = mz.find_optimizers(family="GWO")
adaptive = mz.find_optimizers("Adaptive", taxonomy="swarm")
```

## Evolutionary (8 families, 20 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Coral Reefs Optimization | `CRO` | [evolutionary/cro/](api/evolutionary.md#coralreefsoptimization) | `CoralReefsOptimization`, `OppositionBasedCoralReefsOptimization` |
| Differential Evolution | `DE` | [evolutionary/de/](api/evolutionary.md#differentialevolution) | `DifferentialEvolution`, `AdaptiveDifferentialEvolution`, `SelfAdaptiveDifferentialEvolution`, `SuccessHistoryAdaptiveDifferentialEvolution`, `LinearPopulationReductionSuccessHistoryAdaptiveDifferentialEvolution`, `SelfAdaptivePopulationDifferentialEvolution` |
| Evolutionary Programming | `EP` | [evolutionary/ep/](api/evolutionary.md#evolutionaryprogramming) | `EvolutionaryProgramming`, `LevyFlightEvolutionaryProgramming` |
| Evolution Strategies | `ES` | [evolutionary/es/](api/evolutionary.md#evolutionstrategies) | `EvolutionStrategies`, `LevyFlightEvolutionStrategies` |
| Flower Pollination Algorithm | `FPA` | [evolutionary/fpa/](api/evolutionary.md#flowerpollinationalgorithm) | `FlowerPollinationAlgorithm` |
| Genetic Algorithm | `GA` | [evolutionary/ga/](api/evolutionary.md#geneticalgorithm) | `GeneticAlgorithm`, `SinglePointMutationGeneticAlgorithm`, `MultiPointMutationGeneticAlgorithm`, `EliteSinglePointMutationGeneticAlgorithm`, `EliteMultiPointMutationGeneticAlgorithm` |
| Memetic Algorithm | `MA` | [evolutionary/ma/](api/evolutionary.md#memeticalgorithm) | `MemeticAlgorithm` |
| Differential Search Algorithm * | `DSA` | [evolutionary/dsa/](api/evolutionary.md#differentialsearchalgorithm) | `DifferentialSearchAlgorithm` |
```

## Swarm (55 families, 89 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Artificial Bee Colony | `ABC` | [swarm/abc/](api/swarm.md#artificialbeecolony) | `ArtificialBeeColony` |
| Continuous Ant Colony Optimization | `ACOR` | [swarm/acor/](api/swarm.md#continuousantcolonyoptimization) | `ContinuousAntColonyOptimization` |
| Artificial Gorilla Troops Optimization | `AGTO` | [swarm/agto/](api/swarm.md#artificialgorillatroopsoptimization) | `ArtificialGorillaTroopsOptimization` |
| Ant Lion Optimizer | `ALO` | [swarm/alo/](api/swarm.md#antlionoptimizer) | `AntLionOptimizer`, `DevelopedAntLionOptimizer` |
| Aquila Optimizer | `AO` | [swarm/ao/](api/swarm.md#aquilaoptimizer) | `AquilaOptimizer`, `AdaptiveAquilaOptimizer` |
| Artificial Rabbits Optimization | `ARO` | [swarm/aro/](api/swarm.md#artificialrabbitsoptimization) | `ArtificialRabbitsOptimization` |
| African Vultures Optimization Algorithm | `AVOA` | [swarm/avoa/](api/swarm.md#africanvulturesoptimizationalgorithm) | `AfricanVulturesOptimizationAlgorithm` |
| Bat Algorithm | `BA` | [swarm/ba/](api/swarm.md#batalgorithm) | `BatAlgorithm`, `AdaptiveBatAlgorithm`, `ModifiedBatAlgorithm` |
| Bees Algorithm | `BeesA` | [swarm/beesa/](api/swarm.md#beesalgorithm) | `BeesAlgorithm`, `ProbabilisticBeesAlgorithm` |
| Bald Eagle Search | `BES` | [swarm/bes/](api/swarm.md#baldeaglesearch) | `BaldEagleSearch` |
| Bacterial Foraging Optimization | `BFO` | [swarm/bfo/](api/swarm.md#bacterialforagingoptimization) | `BacterialForagingOptimization`, `AdaptiveBacterialForagingOptimization` |
| Bird Swarm Algorithm | `BSA` | [swarm/bsa/](api/swarm.md#birdswarmalgorithm) | `BirdSwarmAlgorithm` |
| Coyote Optimization Algorithm | `COA` | [swarm/coa/](api/swarm.md#coyoteoptimizationalgorithm) | `CoyoteOptimizationAlgorithm` |
| Cuckoo Search Algorithm | `CSA` | [swarm/csa/](api/swarm.md#cuckoosearchalgorithm) | `CuckooSearchAlgorithm` |
| Cat Swarm Optimization | `CSO` | [swarm/cso/](api/swarm.md#catswarmoptimization) | `CatSwarmOptimization` |
| Dwarf Mongoose Optimization Algorithm | `DMOA` | [swarm/dmoa/](api/swarm.md#dwarfmongooseoptimizationalgorithm) | `DwarfMongooseOptimizationAlgorithm`, `DevelopedDwarfMongooseOptimizationAlgorithm` |
| Dragonfly Optimization | `DO` | [swarm/do/](api/swarm.md#dragonflyoptimization) | `DragonflyOptimization` |
| Elephant Herding Optimization | `EHO` | [swarm/eho/](api/swarm.md#elephantherdingoptimization) | `ElephantHerdingOptimization` |
| Emperor Penguins Colony | `EPC` | [swarm/epc/](api/swarm.md#emperorpenguinscolony) | `EmperorPenguinsColony` |
| Fireworks Algorithm | `FA` | [swarm/fa/](api/swarm.md#fireworksalgorithm) | `FireworksAlgorithm` |
| Fitness-Dependent Optimizer | `FDO` | [swarm/fdo/](api/swarm.md#fitnessdependentoptimizer) | `FitnessDependentOptimizer` |
| Firefly Algorithm | `FFA` | [swarm/ffa/](api/swarm.md#fireflyalgorithm) | `FireflyAlgorithm` |
| Fire Hawk Optimization | `FHO` | [swarm/fho/](api/swarm.md#firehawkoptimization) | `FireHawkOptimization` |
| Fruit Fly Optimization Algorithm | `FOA` | [swarm/foa/](api/swarm.md#fruitflyoptimizationalgorithm) | `FruitFlyOptimizationAlgorithm`, `DevelopedFruitFlyOptimizationAlgorithm`, `WhaleFruitFlyOptimizationAlgorithm` |
| Grasshopper Optimisation Algorithm | `GOA` | [swarm/goa/](api/swarm.md#grasshopperoptimisationalgorithm) | `GrasshopperOptimisationAlgorithm` |
| Grey Wolf Optimizer | `GWO` | [swarm/gwo/](api/swarm.md#greywolfoptimizer) | `GreyWolfOptimizer`, `RandomWalkGreyWolfOptimizer`, `HybridGreyWolfWhaleOptimization`, `ImprovedGreyWolfOptimizer`, `ChaoticGreyWolfOptimizer`, `FuzzyGreyWolfOptimizer`, `IncrementalGreyWolfOptimizer`, `ExpandedGreyWolfOptimizer`, `DiversityEnhancedGreyWolfOptimizer`, `ImprovedOppositionBasedLearningGreyWolfOptimizer`, `OppositionBasedLearningGreyWolfOptimizer`, `EfficientRobustGreyWolfOptimizer`, `CauchyGaussianGreyWolfOptimizer` |
| Honey Badger Algorithm | `HBA` | [swarm/hba/](api/swarm.md#honeybadgeralgorithm) | `HoneyBadgerAlgorithm` |
| Hunger Games Search | `HGS` | [swarm/hgs/](api/swarm.md#hungergamessearch) | `HungerGamesSearch` |
| Harris Hawks Optimization | `HHO` | [swarm/hho/](api/swarm.md#harrishawksoptimization) | `HarrisHawksOptimization` |
| Horse Herd Optimization Algorithm * | `HHOA` | [swarm/hhoa/](api/swarm.md#horseherdoptimizationalgorithm) | `HorseHerdOptimizationAlgorithm` |
| Jaya Algorithm | `JA` | [swarm/ja/](api/swarm.md#jayaalgorithm) | `JayaAlgorithm`, `DevelopedJayaAlgorithm`, `LevyFlightJayaAlgorithm` |
| Moth-Flame Optimization | `MFO` | [swarm/mfo/](api/swarm.md#mothflameoptimization) | `MothFlameOptimization`, `DevelopedMothFlameOptimization` |
| Marine Predators Algorithm | `MPA` | [swarm/mpa/](api/swarm.md#marinepredatorsalgorithm) | `MarinePredatorsAlgorithm` |
| Manta Ray Foraging Optimization | `MRFO` | [swarm/mrfo/](api/swarm.md#mantarayforagingoptimization) | `MantaRayForagingOptimization` |
| Moth Search Algorithm | `MSA` | [swarm/msa/](api/swarm.md#mothsearchalgorithm) | `MothSearchAlgorithm` |
| Naked Mole-Rat Algorithm | `NMRA` | [swarm/nmra/](api/swarm.md#nakedmoleratalgorithm) | `NakedMoleRatAlgorithm`, `ImprovedNakedMoleRatAlgorithm` |
| Pathfinder Algorithm | `PFA` | [swarm/pfa/](api/swarm.md#pathfinderalgorithm) | `PathfinderAlgorithm` |
| Particle Swarm Optimization | `PSO` | [swarm/pso/](api/swarm.md#particleswarmoptimization) | `ParticleSwarmOptimization`, `PhasorParticleSwarmOptimization`, `HierarchicalParticleSwarmOptimizationTimeVaryingAccelerationCoefficients`, `ChaosParticleSwarmOptimization`, `ComprehensiveLearningParticleSwarmOptimization` |
| Sand Cat Swarm Optimization | `SCSO` | [swarm/scso/](api/swarm.md#sandcatswarmoptimization) | `SandCatSwarmOptimization` |
| Sailfish Optimizer | `SFO` | [swarm/sfo/](api/swarm.md#sailfishoptimizer) | `SailfishOptimizer`, `ImprovedSailfishOptimizer` |
| Spotted Hyena Optimizer | `SHO` | [swarm/sho/](api/swarm.md#spottedhyenaoptimizer) | `SpottedHyenaOptimizer` |
| Sea Lion Optimization Algorithm | `SLO` | [swarm/slo/](api/swarm.md#sealionoptimizationalgorithm) | `SeaLionOptimizationAlgorithm`, `ImprovedSeaLionOptimizationAlgorithm`, `ModifiedSeaLionOptimizationAlgorithm` |
| Spider Monkey Optimization | `SMO` | [swarm/smo/](api/swarm.md#spidermonkeyoptimization) | `SpiderMonkeyOptimization` |
| Squirrel Search Algorithm | `SquirrelSA` | [swarm/squirrelsa/](api/swarm.md#squirrelsearchalgorithm) | `SquirrelSearchAlgorithm` |
| Swarm Robotics Search and Rescue | `SRSR` | [swarm/srsr/](api/swarm.md#swarmroboticssearchandrescue) | `SwarmRoboticsSearchAndRescue` |
| Sparrow Search Algorithm | `SSA` | [swarm/ssa/](api/swarm.md#sparrowsearchalgorithm) | `SparrowSearchAlgorithm`, `DevelopedSparrowSearchAlgorithm` |
| Salp Swarm Optimization | `SSO` | [swarm/sso/](api/swarm.md#salpswarmoptimization) | `SalpSwarmOptimization` |
| Social Spider Algorithm | `SSpiderA` | [swarm/sspidera/](api/swarm.md#socialspideralgorithm) | `SocialSpiderAlgorithm` |
| Social Spider Optimization | `SSpiderO` | [swarm/sspidero/](api/swarm.md#socialspideroptimization) | `SocialSpiderOptimization` |
| Tuna Swarm Optimization | `TSO` | [swarm/tso/](api/swarm.md#tunaswarmoptimization) | `TunaSwarmOptimization` |
| Whale Optimization Algorithm | `WOA` | [swarm/woa/](api/swarm.md#whaleoptimizationalgorithm) | `WhaleOptimizationAlgorithm`, `HybridImprovedWhaleOptimizationAlgorithm` |
| Ant Colony Optimization * | `ACO` | [swarm/aco/](api/swarm.md#antcolonyoptimization) | `AntColonyOptimization` |
| Pigeon-Inspired Optimization * | `PIO` | [swarm/pio/](api/swarm.md#pigeoninspiredoptimization) | `PigeonInspiredOptimization` |
| Enhanced Grey Wolf Optimizer * | `EGWO` | [swarm/egwo/](api/swarm.md#enhancedgreywolfoptimizer) | `EnhancedGreyWolfOptimizer` |
| Hybrid Whale Grey Wolf Optimization * | `WOG` | [swarm/wog/](api/swarm.md#hybridwhalegreywolfoptimization) | `HybridWhaleGreyWolfOptimization` |
```

## Physics (11 families, 20 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Archimedes Optimization Algorithm | `ArchOA` | [physics/archoa/](api/physics.md#archimedesoptimizationalgorithm) | `ArchimedesOptimizationAlgorithm` |
| Atom Search Optimization | `ASO` | [physics/aso/](api/physics.md#atomsearchoptimization) | `AtomSearchOptimization` |
| Electromagnetic Field Optimization | `EFO` | [physics/efo/](api/physics.md#electromagneticfieldoptimization) | `ElectromagneticFieldOptimization`, `DevelopedElectromagneticFieldOptimization` |
| Equilibrium Optimizer | `EO` | [physics/eo/](api/physics.md#equilibriumoptimizer) | `EquilibriumOptimizer`, `ModifiedEquilibriumOptimizer`, `AdaptiveEquilibriumOptimizer` |
| Electrical Storm Optimization | `ESO` | [physics/eso/](api/physics.md#electricalstormoptimization) | `ElectricalStormOptimization` |
| Henry Gas Solubility Optimization | `HGSO` | [physics/hgso/](api/physics.md#henrygassolubilityoptimization) | `HenryGasSolubilityOptimization` |
| Multi-Verse Optimizer | `MVO` | [physics/mvo/](api/physics.md#multiverseoptimizer) | `MultiVerseOptimizer`, `DevelopedMultiVerseOptimizer` |
| Nuclear Reaction Optimization | `NRO` | [physics/nro/](api/physics.md#nuclearreactionoptimization) | `NuclearReactionOptimization` |
| Simulated Annealing | `SA` | [physics/sa/](api/physics.md#simulatedannealing) | `SimulatedAnnealing`, `GaussianSimulatedAnnealing`, `SwarmSimulatedAnnealing` |
| Tug of War Optimization | `TWO` | [physics/two/](api/physics.md#tugofwaroptimization) | `TugOfWarOptimization`, `OppositionBasedTugOfWarOptimization`, `LevyFlightTugOfWarOptimization`, `EnhancedTugOfWarOptimization` |
| Wind-Driven Optimization | `WDO` | [physics/wdo/](api/physics.md#winddrivenoptimization) | `WindDrivenOptimization` |
```

## Human (15 families, 30 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Ali Baba and the Forty Thieves | `AFT` | [human/aft/](api/human.md#alibabaandthefortythieves) | `AliBabaAndTheFortyThieves` |
| Battle Royale Optimization | `BRO` | [human/bro/](api/human.md#battleroyaleoptimization) | `BattleRoyaleOptimization`, `DevelopedBattleRoyaleOptimization` |
| Brain Storm Optimization | `BSO` | [human/bso/](api/human.md#brainstormoptimization) | `BrainStormOptimization`, `ImprovedBrainStormOptimization` |
| Culture Algorithm | `CA` | [human/ca/](api/human.md#culturealgorithm) | `CultureAlgorithm` |
| Child Drawing Development Optimization | `CDDO` | [human/cddo/](api/human.md#childdrawingdevelopmentoptimization) | `ChildDrawingDevelopmentOptimization` |
| Coronavirus Herd Immunity Optimization | `CHIO` | [human/chio/](api/human.md#coronavirusherdimmunityoptimization) | `CoronavirusHerdImmunityOptimization`, `DevelopedCoronavirusHerdImmunityOptimization` |
| Forensic-Based Investigation Optimization | `FBIO` | [human/fbio/](api/human.md#forensicbasedinvestigationoptimization) | `ForensicBasedInvestigationOptimization`, `DevelopedForensicBasedInvestigationOptimization` |
| Gaining-Sharing Knowledge-Based Algorithm | `GSKA` | [human/gska/](api/human.md#gainingsharingknowledgebasedalgorithm) | `GainingSharingKnowledgeBasedAlgorithm`, `DevelopedGainingSharingKnowledgeBasedAlgorithm` |
| Imperialist Competitive Algorithm | `ICA` | [human/ica/](api/human.md#imperialistcompetitivealgorithm) | `ImperialistCompetitiveAlgorithm` |
| Life Choice-based Optimization | `LCO` | [human/lco/](api/human.md#lifechoicebasedoptimization) | `LifeChoiceBasedOptimization`, `DevelopedLifeChoiceBasedOptimization`, `ImprovedLifeChoiceBasedOptimization` |
| Queuing Search Algorithm | `QSA` | [human/qsa/](api/human.md#queuingsearchalgorithm) | `QueuingSearchAlgorithm`, `DevelopedQueuingSearchAlgorithm`, `OppositionBasedQueuingSearchAlgorithm`, `LevyFlightQueuingSearchAlgorithm`, `ImprovedQueuingSearchAlgorithm` |
| Search and Rescue Optimization | `SARO` | [human/saro/](api/human.md#searchandrescueoptimization) | `SearchAndRescueOptimization`, `DevelopedSearchAndRescueOptimization` |
| Student Psychology-Based Optimization | `SPBO` | [human/spbo/](api/human.md#studentpsychologybasedoptimization) | `StudentPsychologyBasedOptimization`, `DevelopedStudentPsychologyBasedOptimization` |
| Social Ski Driver Optimization | `SSDO` | [human/ssdo/](api/human.md#socialskidriveroptimization) | `SocialSkiDriverOptimization` |
| Teaching-Learning-Based Optimization | `TLO` | [human/tlo/](api/human.md#teachinglearningbasedoptimization) | `TeachingLearningBasedOptimization`, `ElitistTeachingLearningBasedOptimization`, `ImprovedTeachingLearningBasedOptimization` |
```

## Bio-inspired (11 families, 16 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Biogeography Based Optimization | `BBO` | [bio/bbo/](api/bio.md#biogeographybasedoptimization) | `BiogeographyBasedOptimization`, `DevelopedBiogeographyBasedOptimization` |
| Barnacles Mating Optimizer | `BMO` | [bio/bmo/](api/bio.md#barnaclesmatingoptimizer) | `BarnaclesMatingOptimizer` |
| Earthworm Optimisation Algorithm | `EOA` | [bio/eoa/](api/bio.md#earthwormoptimisationalgorithm) | `EarthwormOptimisationAlgorithm` |
| Invasive Weed Optimization | `IWO` | [bio/iwo/](api/bio.md#invasiveweedoptimization) | `InvasiveWeedOptimization` |
| Satin Bowerbird Optimizer | `SBO` | [bio/sbo/](api/bio.md#satinbowerbirdoptimizer) | `SatinBowerbirdOptimizer`, `DevelopedSatinBowerbirdOptimizer` |
| Slime Mould Algorithm | `SMA` | [bio/sma/](api/bio.md#slimemouldalgorithm) | `SlimeMouldAlgorithm`, `DevelopedSlimeMouldAlgorithm` |
| Seagull Optimization Algorithm | `SOA` | [bio/soa/](api/bio.md#seagulloptimizationalgorithm) | `SeagullOptimizationAlgorithm`, `DevelopedSeagullOptimizationAlgorithm` |
| Symbiotic Organisms Search | `SOS` | [bio/sos/](api/bio.md#symbioticorganismssearch) | `SymbioticOrganismsSearch` |
| Tunicate Swarm Algorithm | `TSA` | [bio/tsa/](api/bio.md#tunicateswarmalgorithm) | `TunicateSwarmAlgorithm` |
| Virus Colony Search | `VCS` | [bio/vcs/](api/bio.md#viruscolonysearch) | `VirusColonySearch`, `DevelopedVirusColonySearch` |
| Wildebeest Herd Optimization | `WHO` | [bio/who/](api/bio.md#wildebeestherdoptimization) | `WildebeestHerdOptimization` |
```

## System (3 families, 8 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Artificial Ecosystem Based Optimization | `AEO` | [system/aeo/](api/system.md#artificialecosystembasedoptimization) | `ArtificialEcosystemBasedOptimization`, `AugmentedArtificialEcosystemBasedOptimization`, `ImprovedArtificialEcosystemBasedOptimization`, `EnhancedArtificialEcosystemBasedOptimization`, `ModifiedArtificialEcosystemBasedOptimization` |
| Germinal Center Optimization | `GCO` | [system/gco/](api/system.md#germinalcenteroptimization) | `GerminalCenterOptimization`, `DevelopedGerminalCenterOptimization` |
| Water Cycle Algorithm | `WCA` | [system/wca/](api/system.md#watercyclealgorithm) | `WaterCycleAlgorithm` |
```

## Mathematics (13 families, 15 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Arithmetic Optimization Algorithm | `AOA` | [mathematics/aoa/](api/mathematics.md#arithmeticoptimizationalgorithm) | `ArithmeticOptimizationAlgorithm` |
| Cross-Entropy Method | `CEM` | [mathematics/cem/](api/mathematics.md#crossentropymethod) | `CrossEntropyMethod` |
| Chaos Game Optimization | `CGO` | [mathematics/cgo/](api/mathematics.md#chaosgameoptimization) | `ChaosGameOptimization` |
| Circle Search Algorithm † | `CircleSA` | [mathematics/circlesa/](api/mathematics.md#circlesearchalgorithm) | `CircleSearchAlgorithm` |
| Gradient-Based Optimizer | `GBO` | [mathematics/gbo/](api/mathematics.md#gradientbasedoptimizer) | `GradientBasedOptimizer` |
| Grid Search * | `GS` | [mathematics/gs/](api/mathematics.md#gridsearch) | `GridSearch` |
| Hill Climbing | `HC` | [mathematics/hc/](api/mathematics.md#hillclimbing) | `HillClimbing`, `SwarmHillClimbing` |
| weIghted meaN oF vectOrs | `INFO` | [mathematics/info/](api/mathematics.md#weightedmeanofvectors) | `WeightedMeanOfVectors` |
| Pareto-like Sequential Sampling | `PSS` | [mathematics/pss/](api/mathematics.md#paretolikesequentialsampling) | `ParetoLikeSequentialSampling` |
| Random Search * | `RS` | [mathematics/rs/](api/mathematics.md#randomsearch) | `RandomSearch` |
| Runge Kutta Optimizer | `RUN` | [mathematics/run/](api/mathematics.md#rungekuttaoptimizer) | `RungeKuttaOptimizer` |
| Sine Cosine Algorithm | `SCA` | [mathematics/sca/](api/mathematics.md#sinecosinealgorithm) | `SineCosineAlgorithm`, `DevelopedSineCosineAlgorithm` |
| Tabu Search * | `TS` | [mathematics/ts/](api/mathematics.md#tabusearch) | `TabuSearch` |
```

## Music (1 family, 2 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Harmony Search | `HS` | [music/hs/](api/music.md#harmonysearch) | `HarmonySearch`, `DevelopedHarmonySearch` |
```

## SOTA (CEC winners) (2 families, 2 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Improved Multi Operator Differential Evolution | `IMODE` | [sota/imode/](api/sota.md#improvedmultioperatordifferentialevolution) | `ImprovedMultiOperatorDifferentialEvolution` |
| Ensemble Sinusoidal Differential Covariance Matrix Adaptation | `LSHADEcnEpSin` | [sota/lshadecnepsin/](api/sota.md#ensemblesinusoidaldifferentialcovariancematrixadaptation) | `EnsembleSinusoidalDifferentialCovarianceMatrixAdaptation` |
```

## Quantum-inspired (4 families, 4 implementations)

```{table}
:class: algorithms-table
:widths: 20 11 21 48

| Family | Acronym | Module | Variants |
| --- | --- | --- | --- |
| Quantum Inspired Genetic Algorithm * | `QIGA` | [quantum/qiga/](api/quantum.md#quantuminspiredgeneticalgorithm) | `QuantumInspiredGeneticAlgorithm` |
| Quantum Genetic Algorithm * | `QGA` | [quantum/qga/](api/quantum.md#quantumgeneticalgorithm) | `QuantumGeneticAlgorithm` |
| Quantum-behaved Particle Swarm Optimization * | `QPSO` | [quantum/qpso/](api/quantum.md#quantumbehavedparticleswarmoptimization) | `QuantumBehavedParticleSwarmOptimization` |
| Quantum Inspired Grey Wolf Optimizer * | `QGWO` | [quantum/qgwo/](api/quantum.md#quantuminspiredgreywolfoptimizer) | `QuantumInspiredGreyWolfOptimizer` |
```

\* paper-derived: added from the papers list rather than the main
reference catalogue.

† `CircleSA` is listed as `OriginalCSA` in the references and renamed
here to avoid colliding with Cuckoo Search.
