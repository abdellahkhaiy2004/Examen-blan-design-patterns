# Examen Design Patterns - Réseau de neurones artificiels

**Réalisé par :** Abdellah Khaiy
**Filière :** GLSID
**Établissement :** ENSET Mohammedia

Modélisation et implémentation orientée objet, en Java, d'un réseau de neurones artificiels en appliquant les design patterns adaptés, avec deux aspects AspectJ pour la journalisation et la sécurité.

Le rapport complet (conception, code et tests) est dans [`rapport/rapport.pdf`](rapport/rapport.pdf).

![Diagramme de classes](docs/diagrams/class-diagram.png)

## Design patterns appliqués

| Contrainte de l'énoncé | Pattern | Classes |
|---|---|---|
| a. Fonctions d'activation interchangeables | Strategy | `ActivationFunction`, `Sigmoid`, `Identity`, `SoftMax`, `ReLU`, `Tanh` |
| b. Adapter une ancienne fonction d'activation | Adapter | `LegacyActivationAdapter`, `LegacyActivationFunction` |
| c. États Construction, Training et Trained | State | `NetworkState`, `ConstructionState`, `TrainingState`, `TrainedState` |
| d. Notifier un tableau de bord | Observer | `NetworkObserver`, `NetworkEvent`, `Dashboard` |
| e. Fonctionnalités ajoutées dynamiquement aux couches | Decorator | `LayerDecorator`, `TimingLayerDecorator`, `StatisticsLayerDecorator`, `ClippingLayerDecorator` |
| f. Journalisation de toutes les méthodes | Aspect | `LoggingAspect` |
| g. Sécurité de l'application | Aspect | `SecurityAspect`, `@Secured`, `SecurityContext` |

**Améliorations (question 4) :** Builder (`NeuralNetworkBuilder`), Factory (`ActivationFunctionFactory`), Singleton (`SecurityContext`), Template Method (`AbstractLayer`), Strategy (`TrainingStrategy`, `WeightInitializer`) et Visitor (`NetworkVisitor`, `SummaryVisitor`).

## Cycle de vie du réseau

![Diagramme d'états](docs/diagrams/state-diagram.png)

- `fit()` valide l'architecture puis lance `train()` : CONSTRUCTION -> TRAINING -> TRAINED.
- `predict()` n'est autorisé qu'en état TRAINED.
- `reset()` ramène un réseau entraîné en construction.

## Exemple

```java
SecurityContext.getInstance().authenticate("scientist", "scientist123");

NeuralNetwork network = NeuralNetworkBuilder.create("figure-11.1")
        .inputLayer(3)
        .hiddenLayer(5, "sigmoid")
        .outputLayer(2, "softmax")
        .observer(new Dashboard())
        .build();

network.decorateLayer(1, TimingLayerDecorator::new);
network.fit(inputs, targets, 1000);
double[] y = network.predict(new double[]{0.9, 0.8, 0.95});

network.setActivationFunction(1, new LegacyActivationAdapter(new LegacyTanhFunction()));
```

## Utilisateurs de démonstration

| Utilisateur | Mot de passe | Droits |
|---|---|---|
| `admin` | `admin123` | tous |
| `scientist` | `scientist123` | construire, entraîner, prédire |
| `user` | `user123` | prédire uniquement |

## Lancer le projet

Prérequis : JDK 21. Le wrapper Maven télécharge Maven et les dépendances.

```powershell
.\mvnw.cmd test
```

```powershell
.\mvnw.cmd compile exec:java
```

Le journal de toutes les méthodes est écrit dans `logs/neural-network.log`. La sortie de la démonstration est dans [`docs/demo-output.txt`](docs/demo-output.txt).

## Tests

36 tests JUnit 5, tous réussis : fonctions d'activation, Adapter, Factory, neurones et connexions, transitions d'état, décorateurs, sécurité, apprentissage (AND, OR) et Visitor.

## Structure

```text
src/main/java/ma/enset/neuralnetwork
├── activation/          Strategy, Factory
│   └── legacy/          Adapter
├── core/                Neuron, Connection
├── layer/               Layer, AbstractLayer (Template Method), couches
│   └── decorator/       Decorator
├── network/             NeuralNetwork, State
├── observer/            Observer, Dashboard
├── training/            TrainingStrategy, BackPropagationTrainer
├── init/                WeightInitializer
├── builder/             NeuralNetworkBuilder
├── visitor/             NetworkVisitor, SummaryVisitor
├── security/            @Secured, SecurityContext
├── aspects/             LoggingAspect, SecurityAspect
└── Main.java            démonstration
```
