# Simulation d'un Robot Mobile

## Présentation

Ce projet est une simulation scientifique et pédagogique d'un robot mobile différentiel.
L'objectif est d'implémenter la cinématique d'un robot à deux roues motrices et de simuler la navigation, l'évitement d'obstacles, et le suivi d'objectifs sans avoir recours à des moteurs physiques tiers.

## Paramètres Physiques Imposés

Le cœur de simulation (le "moteur") respecte scrupuleusement les contraintes suivantes :
- **Δt** : 0.1 s (intervalle de temps fondamental de la boucle de calcul)
- **D** : 0.05 m (entraxe des roues)
- **Rr** : 0.05 m (rayon des roues)
- **R0** : 0.02 m (rayon du robot)
- **ω0Max** : 10 rad/s (vitesse de rotation maximale des roues)
- **Δω0Max** : 2 rad/s² (accélération maximale des roues)

## Architecture

Le projet est structuré selon une architecture stricte de séparation des responsabilités :
- **Le Moteur (`src/engine/robotSimulation.ts`)** : Il est la **source de vérité unique**. Il calcule la cinématique, les collisions, l'évolution temporelle. L'interface graphique ne modifie *jamais* les variables physiques internes (comme X, Y, alpha) directement. Le contrôleur automatique modifie uniquement les consignes `wg_des` et `wd_des`.
- **L'Interface (React/Vite)** : Une couche de présentation (Dashboard 3 zones) qui s'abonne à l'état du moteur pour visualiser la télémétrie, la trajectoire, et les cartes en temps réel. 

## Fonctionnalités (UI)

- **Mode Manuel / Auto** : Pilotage au clavier ou algorithme d'évitement autonome.
- **Télémétrie & Graphiques** : Vitesse linéaire, angulaire, et vitesses des roues en temps réel.
- **Système de Scénarios** : Prise en charge des fichiers `.obs` (obstacles) et `.pts` (points d'objectifs).
- **Export** : Exportation de l'historique complet (positions, vitesses, consignes) en `JSON` et `CSV`.
- **Outils** : Zoom, Pause/Reprise (Espace), Reset, Replay complet de l'historique.

## Lancement du Projet

```bash
# Installation des dépendances
npm install

# Lancement du serveur de développement
npm run dev

# Construction pour la production
npm run build
```

## Structure des Fichiers

- `src/engine/` : Logique de simulation pure (Moteur).
- `src/components/` : Composants UI, incluant le Dashboard de simulation et les panneaux (MiniMap, Graphiques).
- `src/App.tsx` : Point d'entrée et gestion du routage React Router.
"# robotique" 
"# robotique" 
