# SoukElFallah -- IA Agentique pour la Traçabilité Agricole et le Suivi des Prix

## Présentation du projet

SoukElFallah est une solution intelligente basée sur l'intelligence
artificielle agentique, destinée à améliorer la traçabilité des produits
agricoles, surveiller les prix du marché et faciliter la mise en
relation entre producteurs et acheteurs.

Le projet combine des agents intelligents et plusieurs technologies
d'intégration afin d'assurer le suivi des entrepôts, la détection des
anomalies de prix et la transparence des transactions agricoles.

## Objectifs

-   Assurer la traçabilité des produits agricoles.
-   Surveiller les conditions de stockage des entrepôts.
-   Détecter les pics de prix spéculatifs.
-   Faciliter la mise en relation entre producteurs et acheteurs.
-   Garantir la transparence de la qualité et des transactions.

## Fonctionnalités principales

-   **IA Agentique :** orchestration d'une boucle d'agents intelligents
    avec LangGraph.
-   **Surveillance des entrepôts :** collecte et analyse des données de
    télémétrie.
-   **Détection des anomalies :** utilisation d'Isolation Forest pour
    identifier les variations inhabituelles des prix.
-   **Mise en relation :** connexion entre producteurs et acheteurs via
    MCP.
-   **Traçabilité :** suivi de la provenance des produits et des marges.
-   **Smart Contracts :** gestion des preuves de qualité et des
    paiements.

## Technologies utilisées

  Technologie        Utilisation
  ------------------ -------------------------------------------
  Python             Langage principal
  Django             Backend
  LangGraph          Orchestration des agents IA
  MCP                Communication avec les outils et services
  gRPC               Flux de capteurs et de prix
  REST API           Gestion des lots de récolte
  GraphQL            Provenance et marges
  Isolation Forest   Détection des anomalies
  Smart Contracts    Validation des transactions

## Architecture technique

Le système repose sur plusieurs composants complémentaires :

1.  **Agent de surveillance :** collecte les données des entrepôts.
2.  **Agent d'analyse :** détecte les anomalies et les pics de prix.
3.  **Agent de mise en relation :** facilite les échanges entre
    producteurs et acheteurs via MCP.
4.  **Module de traçabilité :** assure le suivi de la provenance et de
    la qualité.
5.  **Module de transaction :** gère les preuves de qualité et les
    paiements via Smart Contracts.

## Flux de fonctionnement

1.  Collecte des données agricoles et des informations de prix.
2.  Analyse des données par les agents intelligents.
3.  Détection des anomalies à l'aide d'Isolation Forest.
4.  Mise en relation des producteurs et des acheteurs.
5.  Vérification de la qualité et suivi de la provenance.
6.  Validation des transactions via Smart Contracts.

## Développement

Le projet comprend la conception d'une architecture agentique avec
LangGraph, le développement d'un serveur MCP personnalisé nommé
**SoukTraceMCP** et l'intégration de plusieurs interfaces de
communication : gRPC, REST et GraphQL.

## Membres de l'équipe

-   Ajbouni Siwar
-   Yasmine Aidi
-   Farah Guesmi

## Statut du projet

Projet académique.

## Mots-clés

`Artificial Intelligence` `Agentic AI` `Agriculture` `LangGraph` `MCP`
`Django` `Python` `gRPC` `REST API` `GraphQL` `Isolation Forest`
`Smart Contracts` `Traceability`
