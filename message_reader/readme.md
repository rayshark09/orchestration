### Definition des classes
## liste des classes nécessires
- prospects;
- employés;
- commandes;
- conversations; <!-- le bloc composées de ceux qui échangent et des messages -->
- message <!-- le contenue de la conversation -->;
- create_order_success <!-- notification après process de cration réussi;peut être reconstituer dynamiquement à partir de la table commande -->;
- create_order_warnings <!-- Pour remonter ce que le llm n'a pas pu extraire vers l'humain et pour evaluer le ratio erreur réussite -->;
- produit de la boite <!-- liste des produits de la boite -->;
- categorie des produits <!-- les produits sont régroupés en catégories -->;

## Champs de chaque classe
# prospets
- username;
- mail;
- phone number;

# employés
- Nom;
- prénom;
- username;
- date de naissance;
- adresse;
- etc (des champs pertinents)

# commandes
- Identifiant de la commande;
- conversation;
- Nom du client;
- prenom du client;
- produit(s);
- quantité;
- discount (optionnel);
- montant de la commande;
- date de la commande (now);
- statut (traité/annulé/en cours);
- statut du paiement (partiel/complet/null);
- montant versé;
- raison de l'annulation;
- etc (des champs pertinents);

# conversations
- employé;
- prospect;
- messages;

# messages
- expediteur (employé.username/prospect.username);
- destinataire (employé.username/prospect.username);
- contenu;
- date envoie;
- accusé de delivrance;
- etat de lecture;
- etc.

# create_order_success
- converstaion;
- commande;
- date de création;
# create_order_warnings;
<!-- cette classe c'est pour faire un retour vers l'utilisateur avec des entrées manquantes pour validation -->
- conversation;
- date de création
<!-- ci dessous tous les champs de la commande à valider par l'humain -->
- Identifiant de la commande;
- Nom du client;
- prenom du client;
- produit(s);
- quantité;
- discount (optionnel);
- montant de la commande;
- date de la commande (now);
- statut (traité/annulé/en cours);
- statut du paiement (partiel/complet/null);
- montant versé;
- raison de l'annulation;
- etc (des champs pertinents);
- etat de l'avertissement (traité/non traité)

# produit de la boite
- Nom du produit;
- sku;
- valeur du produit;
- etc(champ necessaire);

# categorie des produits
<!-- les produits sont regroupés en catégorie -->
- Nom de la catégorie;
- etc champ necessaire; 


données à générer:
- engaged visitor
- employee
- customer
- conversation 
- message
- produit
- sender identity




Corrections ou validations restantes
Corriger Message.__str__().
Renforcer la correspondance sender_type / FK.
Retirer le CheckConstraint invalide sur le ManyToMany de OrderWarning.
Vérifier les messages déclencheurs dans le service métier.
Renforcer la cohérence NotificationContent.type / FK.
Vérifier la conversation liée au contenu de la notification.
Corriger Notification.__str__().
Vérifier la cohérence du sender avec la conversation.
Ajouter éventuellement un CheckConstraint pour l'adresse non vide.




Conversation_002
    engagedVisitor = V001

Message_002
    conversation = Conversation_002
    sender = Customer_001


Techniquement, les FK existent. Mais l'identité du sender ne correspond pas au participant côté client de la conversation.

Ce problème n'est pas résolu par SenderIdentity.

Il faut donc prévoir une validation applicative qui vérifie, pour chaque message :
- Si le sender est un employé, qu'il corresponde à l'employé autorisé dans la conversation.
- Si le sender est un client, qu'il corresponde au client de la conversation.
- Si le sender est un visiteur, qu'il corresponde au visiteur de la conversation.
Cela ne signifie pas nécessairement que ton modèle doit être modifié. Cela signifie que ton service de création des messages doit garantir cette cohérence.







Famille	Nombre
Commandes directes	12
Commandes progressives	12
Commandes multi-produits	10
Modifications de commandes en cours	12
Ambiguïtés	10
Informations manquantes	12
Questions sans achat	8
Annulations	8
Produits indisponibles ou inconnus	8
Cas techniques ou contradictoires	8
Total	100