from __future__ import annotations

import logging
import re
import unicodedata
import random
import json
import csv
import requests
import threading
from uuid import UUID
from pathlib import Path
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Annotated, TypedDict
from pydantic import Field
from concurrent.futures import ThreadPoolExecutor, as_completed

from django.db import transaction, connection, models
from django.shortcuts import get_object_or_404
from agent.models import ( Customer, Employee, EngagedVisitor, SenderIdentity, 
                          Product, Conversation, Message)
from data_generator.models import ConversationGroundTruthModel
from data_generator.schema.process import (ConversationGroundTruth, OrderGroundTruth, 
    OrderItemGroundTruth, LLMConversationMessagesResponse, LLMMessageItem, RunRegistry)
from data_generator.schema.conversation_graph import ConversationGraphState


logger = logging.getLogger(__name__)

RANDOM_USER_API_URL = "https://randomuser.me/api/"
MAX_RESULTS_PER_REQUEST = 5000
BULK_BATCH_SIZE = 1000


#---------------------------- Récupère le dernier indice numérique ----------------
def get_last_index(model_cls: models.Model, prefix: str, id_field: str = "id") -> int:
    """
    Récupère le dernier indice numérique encodé (ex: 1 pour 'CONV00001').
    Retourne 0 si la table est vide ou si aucun ID valide ne correspond au préfixe.
    """
    last_obj = (
        model_cls.objects.filter(**{f"{id_field}__startswith": prefix})
        .order_by(f"-{id_field}")
        .only(id_field)
        .first()
    )

    if not last_obj:
        return 0

    raw_id: str | UUID = getattr(last_obj, id_field)
    suffix = raw_id[len(prefix):]

    return int(suffix) if suffix.isdigit() else 0







#*************************** Customer Employee EngagedVisitor Generation ****************************

def _slugify_part(value: str) -> str:
    """Normalise une chaîne en minuscules ASCII alphanumériques."""
    normalized = unicodedata.normalize("NFKD", value or "")
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "", ascii_only.lower())


def _fallback_profile(index: int, role: str) -> dict[str, str]:
    """Profil de repli si l'API Random User Generator est indisponible."""
    first = f"Prenom{index}"
    last = f"Nom{index}"
    return {
        "prenom": first,
        "nom": last,
        "email": f"{role}_{index:05d}@example.com",
        "phone": f"+2217000{index:05d}"[:30],
        "username": f"{role}_{index:05d}",
    }


def _fetch_random_users(total_needed: int, role: str) -> list[dict[str, str]]:
    """Récupère `total_needed` profils depuis Random User Generator par lots."""
    if total_needed <= 0:
        return []

    profiles: list[dict[str, str]] = []
    remaining = total_needed
    next_index = 1

    while remaining > 0:
        batch_size = min(remaining, MAX_RESULTS_PER_REQUEST)
        url = f"{RANDOM_USER_API_URL}?results={batch_size}&nat=fr,gb,us,ca"

        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            results = payload.get("results", [])
            if not results:
                raise ValueError("Réponse vide de l'API Random User Generator")

            for item in results:
                name_data = item.get("name", {})
                login_data = item.get("login", {})
                first = (name_data.get("first") or f"Prenom{next_index}")[:100]
                last = (name_data.get("last") or f"Nom{next_index}")[:100]
                raw_email = (item.get("email") or f"{role}_{next_index:05d}@example.com")[:254]
                raw_phone = re.sub(r"\s+", " ", (item.get("phone") or "").strip())[:30]
                raw_username = _slugify_part(login_data.get("username") or f"{first}.{last}")

                base_user = raw_username or f"{first}_{last}".lower()
                unique_username = f"{base_user}_{next_index:05d}"[:150]

                profiles.append(
                    {
                        "prenom": first,
                        "nom": last,
                        "email": raw_email,
                        "phone": raw_phone or f"+2217000{next_index:05d}"[:30],
                        "username": unique_username,
                    }
                )
                next_index += 1

            remaining = total_needed - len(profiles)

        except (TimeoutError, ValueError, Exception) as exc:
            logger.warning(
                "Échec de récupération Random User (%s, lot=%s) : %s. Utilisation du repli local.",
                role,
                batch_size,
                exc,
            )
            while len(profiles) < total_needed:
                profiles.append(_fallback_profile(next_index, role))
                next_index += 1
            break

    return profiles[:total_needed]


def generate_actors(
    nb_engaged_visitors: Annotated[
        int, 
        Field(gt=0, le=1000)
        ],
    nb_employees: Annotated[
        int, 
        Field(gt=0, le=100)
        ],
    nb_customers: Annotated[
        int, 
        Field(gt=0, le=100)
        ],
    add: bool | None,
) -> tuple[list[Any], list[Any], list[Any]]:
    """
    Génère en mémoire (sans écrire en base) des listes d'instances :
    - EngagedVisitor (`V00001`..`V10000`, `session_id = visitor_session_{id}`)
    - Employee (`E00001`..`E10000`, `username` unique, `nom`, `prenom`)
    - Customer (`C00001`..`C10000`, `nom`, `prenom`, `email`, `phone`)
    """
    for label, count in (
        ("nb_engaged_visitors", nb_engaged_visitors),
        ("nb_employees", nb_employees),
        ("nb_customers", nb_customers),
    ):
        if count < 0:
            raise ValueError(f"{label} doit être supérieur ou égal à 0 (reçu : {count}).")
        if label == "nb_engaged_visitors" and count > 1000:
            raise ValueError(f"{label} ne doit pas dépasser 1000 (reçu : {count}).")
        if count > 100:
            raise ValueError(f"{label} ne doit pas dépasser 1 000 (reçu : {count}).")


    visitors: list[EngagedVisitor] = []
    last_visitor_idx = get_last_index(EngagedVisitor, "V") if add else 0

    for i in range(last_visitor_idx + 1, nb_engaged_visitors + last_visitor_idx + 1):
        visitor_id = f"V{i:05d}"[:50]
        session_id = f"visitor_session_{visitor_id}"[:128]
        visitors.append(
            EngagedVisitor(
                id=visitor_id,
                session_id=session_id,
            )
        )

    employee_profiles = _fetch_random_users(nb_employees, role="emp")
    employees: list[Employee] = []
    last_employee_idx = get_last_index(Employee, "E") if add else 0
    for i, profile in enumerate(employee_profiles, start=last_employee_idx + 1):
        emp_id = f"E{i:05d}"[:50]
        employees.append(
            Employee(
                id=emp_id,
                username=profile["username"][:150],
                nom=profile["nom"][:100],
                prenom=profile["prenom"][:100],
            )
        )

    customer_profiles = _fetch_random_users(nb_customers, role="cust")
    customers: list[Customer] = []
    last_customer_idx = get_last_index(Customer, "C") if add else 0
    for i, profile in enumerate(customer_profiles, start=last_customer_idx + 1):
        cust_id = f"C{i:05d}"[:50]
        customers.append(
            Customer(
                id=cust_id,
                nom=profile["nom"][:100],
                prenom=profile["prenom"][:100],
                email=profile["email"],
                phone=profile["phone"][:30],
            )
        )

    return visitors, employees, customers


def save_actors_to_db(
    visitors: list[EngagedVisitor],
    employees: list[Employee],
    customers: list[Customer],
    registry: RunRegistry,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> dict[str, int]:
    """Persiste les listes générées en base dans une transaction atomique."""
    
    with transaction.atomic():
        created_visitors = (
            EngagedVisitor.objects.bulk_create(
                visitors,
                batch_size=batch_size,
                ignore_conflicts=ignore_conflicts,
            )
            if visitors
            else []
        )
        created_employees = (
            Employee.objects.bulk_create(
                employees,
                batch_size=batch_size,
                ignore_conflicts=ignore_conflicts,
            )
            if employees
            else []
        )
        created_customers = (
            Customer.objects.bulk_create(
                customers,
                batch_size=batch_size,
                ignore_conflicts=ignore_conflicts,
            )
            if customers
            else []
        )

    visitor_ids = [v.id for v in created_visitors]
    employee_ids = [e.id for e in created_employees]
    customer_ids = [c.id for c in created_customers]

    registry.customer_ids.extend(customer_ids)
    registry.employee_ids.extend(employee_ids)
    registry.visitor_ids.extend(visitor_ids)

    return {
        "engaged_visitors": len(created_visitors),
        "employees": len(created_employees),
        "customers": len(created_customers),
    }


def generate_and_save_actors(
    registry: RunRegistry,
    add:bool | None,
    nb_engaged_visitors: int = 0,
    nb_employees: int = 0,
    nb_customers: int = 0,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> tuple[tuple[list[Any], list[Any], list[Any]], dict[str, int]]:
    """Génère les instances en mémoire puis les écrit en base de manière atomique."""
    visitors, employees, customers = generate_actors(
        nb_engaged_visitors=nb_engaged_visitors,
        nb_employees=nb_employees,
        nb_customers=nb_customers,
        add=add,
    )
    counts = save_actors_to_db(
        visitors=visitors,
        employees=employees,
        customers=customers,
        registry=registry,
        batch_size=batch_size,
        ignore_conflicts=ignore_conflicts,
    )
    return (visitors, employees, customers), counts


#********************************* Sender Identity ****************************************
def generate_sender_identities(
    add: bool,
    visitors: list[EngagedVisitor] | None = None,
    employees: list[Employee] | None = None,
    customers: list[Customer] | None = None,
) -> list[SenderIdentity]:
    """
    Génère en mémoire (sans écrire en base) une liste d'instances `SenderIdentity`
    à partir des listes fournies ou, à défaut, récupérées depuis la base de données.
    Respecte la règle d'exclusivité : un seul type renseigné (`visitor`, `customer`, `employee`).
    """
    if not add:
        visitor_items = list(EngagedVisitor.objects.all())
        employee_items = list(Employee.objects.all())
        customer_items = list(Customer.objects.all())


    elif add and all(
        value is None for value in (visitors, employees, customers)
    ):
        raise ValueError(
            "Lors d'un ajout de données, au moins une de ces valeurs doit être donnée."
        )
    else:
        visitor_items = list(visitors) if visitors else []
        employee_items = list(employees) if employees else []
        customer_items = list(customers)  if customers else []

    identities: list[SenderIdentity] = []

    for visitor in visitor_items:
        identities.append(
            SenderIdentity(
                id=f"SI-{visitor.id}"[:128],
                sender_type=SenderIdentity.SenderType.ENGAGED_VISITOR,
                engaged_visitor=visitor,
                customer=None,
                employee=None,
            )
        )

    for employee in employee_items:
        identities.append(
            SenderIdentity(
                id=f"SI-{employee.id}"[:128],
                sender_type=SenderIdentity.SenderType.EMPLOYEE,
                engaged_visitor=None,
                customer=None,
                employee=employee,
            )
        )

    for customer in customer_items:
        identities.append(
            SenderIdentity(
                id=f"SI-{customer.id}"[:128],
                sender_type=SenderIdentity.SenderType.CUSTOMER,
                engaged_visitor=None,
                customer=customer,
                employee=None,
            )
        )

    return identities


def save_sender_identities_to_db(
    identities: list[Any],
    registry: RunRegistry,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> int:
    """Persiste les `SenderIdentity` en base dans une transaction atomique."""

    if not identities:
        return 0

    with transaction.atomic():
        created = SenderIdentity.objects.bulk_create(
            identities,
            batch_size=batch_size,
            ignore_conflicts=ignore_conflicts,
        )

    sender_ids = [s.id for s in created]
    registry.sender_identity_ids.extend(sender_ids)

    return len(created)


def generate_and_save_sender_identities(
    registry: RunRegistry,
    add:bool,
    visitors: list[Any] | None = None,
    employees: list[Any] | None = None,
    customers: list[Any] | None = None,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> tuple[list[Any], int]:
    """Récupère les acteurs (ou utilise ceux passés), génère les `SenderIdentity` et les sauvegarde."""

    identities = generate_sender_identities(
        add=add,
        visitors=visitors,
        employees=employees,
        customers=customers,
    )
    count = save_sender_identities_to_db(
        identities=identities,
        registry=registry,
        batch_size=batch_size,
        ignore_conflicts=ignore_conflicts,
    )
    return identities, count


#*********************************** Conversation ******************************************


def generate_conversations(
    add: bool,
    nb_conversations: Annotated[int, Field(gt=0, le=5000)]=1,
    employees: list[Employee] | None = None,
    visitors: list[EngagedVisitor] | None = None,
    customers: list[Customer] | None = None,
    seed: int=99,
) -> list[Any]:
    """
    Génère en mémoire (sans écrire en base) `nb_conversations` instances de `Conversation`
    avec des IDs lisibles (`CONV-00001`, `CONV-00002`, ...).

    Règles :
    - Jusqu'à 60 % des conversations sont attribuées aux `EngagedVisitor` (les `n` premiers ;
      si moins de `n` visiteurs disponibles, on prend tous ceux disponibles et le reste passe
      aux `Customer`).
    - Les conversations restantes sont attribuées à des `Customer` tirés selon une loi uniforme
      discrète (avec remise : un même client peut donc apparaître plusieurs fois).
    - Chaque conversation reçoit un `Employee` tiré selon une loi uniforme discrète.
    - `last_processed_message` reste à `None` lors de la génération initiale.
    """
    if nb_conversations < 0:
        raise ValueError(
            f"nb_conversations doit être supérieur ou égal à 0 (reçu : {nb_conversations})."
        )
    if nb_conversations == 0:
        return []


    if not add:
        visitor_items = list(EngagedVisitor.objects.all())
        employee_items = list(Employee.objects.all())
        customer_items = list(Customer.objects.all())

        if not employee_items:
            raise ValueError("Aucun Employee disponible pour créer des conversations.")
    else:
        if not employees:
            raise ValueError("Aucun Employee disponible pour créer des conversations.")  
        elif all(value is None for value in (visitors, customers)):  
            raise ValueError(
                "Lors d'un ajout de conversation, au moins un visiteur ou un customer doit être " \
                "renseigné"
            )
        
        visitor_items = list(visitors) if visitors else []
        employee_items = list(employees)
        customer_items = list(customers) if customers else []



    rng = random.Random(seed)

    # tous les visiteurs ont une conversation idéalement
    actual_visitor_convs = min(nb_conversations, len(visitor_items))
    actual_customer_convs = nb_conversations - actual_visitor_convs

    if actual_customer_convs > 0 and not customer_items:
        raise ValueError(
            f"Besoin de {actual_customer_convs} conversations clients, mais aucun Customer n'est disponible."
        )

    # 1. Conversations attribuées aux visiteurs engagés
    if actual_visitor_convs > 0:
        visitor_assignments: list[tuple[Any, Any]] = [
            (visitor_items[i], None) for i in range(actual_visitor_convs)
        ]
    else:
        visitor_assignments = []

    # 2. Conversations restantes attribuées aux clients via tirage uniforme discret (avec remise)
    if actual_customer_convs > 0:
        customer_assignments: list[tuple[Any, Any]] = [
            (None, rng.choice(customer_items)) for _ in range(actual_customer_convs)
        ]
    else:
        customer_assignments = []

    actor_assignments = visitor_assignments + customer_assignments

    rng.shuffle(actor_assignments)

    conversations: list[Conversation] = []
    for idx, (visitor, customer) in enumerate(actor_assignments, start=1):
        conv_id = f"CONV-{idx:05d}"[:50]
        employee = rng.choice(employee_items)

        conversations.append(
            Conversation(
                id=conv_id,
                employee=employee,
                engagedVisitor=visitor,
                customer=customer,
                last_processed_message=None,
            )
        )

    return conversations


def save_conversations_to_db(
    conversations: list[Any],
    registry: RunRegistry,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> int:
    """Persiste les instances de `Conversation` en base dans une transaction atomique."""

    if not conversations:
        return 0

    with transaction.atomic():
        created = Conversation.objects.bulk_create(
            conversations,
            batch_size=batch_size,
            ignore_conflicts=ignore_conflicts,
        )
    conversation_ids = list(Conversation.objects.values_list("id", flat=True))
    registry.conversation_ids.extend(conversation_ids)

    return len(created)


def generate_and_save_conversations(
    nb_conversations: int,
    registry: RunRegistry,
    add:bool,
    employees: list[Any] | None = None,
    visitors: list[Any] | None = None,
    customers: list[Any] | None = None,
    seed: int=99,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> tuple[list[Any], int]:
    """Génère les conversations en mémoire puis les sauvegarde en base atomiquement."""
    conversations = generate_conversations(
        add=add,
        nb_conversations=nb_conversations,
        employees=employees,
        visitors=visitors,
        customers=customers,
        seed=seed,
    )
    count = save_conversations_to_db(
        registry=registry,
        conversations=conversations,
        batch_size=batch_size,
        ignore_conflicts=ignore_conflicts,
    )
    return conversations, count


#*********************************** Product ******************************************



DUMMYJSON_PRODUCTS_URL = "https://dummyjson.com/products"
MAX_LIMIT_PER_REQUEST2 = 100
INACTIVE_RATIO = 0.2


def _to_decimal_price(raw_price: Any, index: int) -> Decimal:
    """Convertit un prix brut en Decimal positif arrondi à 2 décimales."""
    try:
        value = Decimal(str(raw_price))
        if value.is_nan() or value.is_infinite() or value < 0:
            raise InvalidOperation("Prix invalide")
    except (InvalidOperation, ValueError, TypeError):
        value = Decimal(1000 * index)

    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _fallback_product(index: int) -> dict[str, Any]:
    """Produit de repli si DummyJSON est indisponible."""
    return {
        "title": f"Produit Démo {index:05d}",
        "sku": f"SKU-{index:05d}",
        "price": Decimal(f"{index * 1000}.00"),
        "category": "general",
    }


def _fetch_dummyjson_products(total_needed: int) -> list[dict[str, Any]]:
    """Récupère `total_needed` entrées produits depuis DummyJSON par pagination."""
    if total_needed <= 0:
        return []

    collected: list[dict[str, Any]] = []
    seen_skus: set[str] = set()
    skip = 0
    next_index = 1

    while len(collected) < total_needed:
        remaining = total_needed - len(collected)
        limit = min(remaining, MAX_LIMIT_PER_REQUEST2)
        url = f"{DUMMYJSON_PRODUCTS_URL}?limit={limit}&skip={skip}"

        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            items = payload.get("products", [])
            if not items:
                break

            for item in items:

                title= (item.get("title") or f"Produit {next_index:05d}").strip()[:200]

                sku = str(item.get("sku") or f"SKU-{next_index:05d}").strip()[:64]

                if sku in seen_skus:
                    sku = f"{sku[:57]}-{next_index:05d}"[:64]
                seen_skus.add(sku)

                price = _to_decimal_price(item.get("price"), next_index)
                raw_category = (item.get("category") or "").strip()
                category = raw_category[:100]
                description = (item.get("description") or "").strip()[:300]

                collected.append(
                    {
                        "title": title,
                        "sku": sku,
                        "price": price,
                        "category": category,
                        "description": description,
                    }
                )
                next_index += 1

            skip += len(items)

        except (TimeoutError, ValueError) as exc:
            logger.warning(
                "Échec DummyJSON (skip=%s, limit=%s) : %s. Utilisation du repli local.",
                skip,
                limit,
                exc,
            )

            while len(collected) < total_needed:
                fallback = _fallback_product(next_index)
                sku = fallback["sku"]
                if sku in seen_skus:
                    sku = f"SKU-FB-{next_index:05d}"[:64]
                seen_skus.add(sku)
                fallback["sku"] = sku
                collected.append(fallback)
                next_index += 1
            break

    return collected[:total_needed]


def generate_products(
    add:bool,
    nbre_produit: Annotated[int, Field(gt=0, le=5000)]=1,
    inactive_ratio: float = INACTIVE_RATIO,
    seed: int=99,
) -> list[Any]:
    """
    Génère en mémoire (sans écrire en base) `nbre_produit` instances de `Product`.

    - Les derniers `round(inactive_ratio * nbre_produit)` produits sont marqués
      `is_active=False` (avec `inactive_ratio=0.2` par défaut).
    - Les autres ont `is_active=True`.
    """
    if nbre_produit < 0:
        raise ValueError(f"nbre_produit doit être supérieur ou égal à 0 (reçu : {nbre_produit}).")
    if not (0.0 <= inactive_ratio <= 1.0):
        raise ValueError(
            f"inactive_ratio doit être compris entre 0.0 et 1.0 (reçu : {inactive_ratio})."
        )
    if nbre_produit == 0:
        return []


    rng = random.Random(seed)
    raw_products = _fetch_dummyjson_products(nbre_produit)

    nb_inactive = round(inactive_ratio * nbre_produit)
    first_inactive_idx = nbre_produit - nb_inactive

    # Mélange léger optionnel pour varier l'ordre si un seed est fourni
    rng.shuffle(raw_products)

    products: list[Product] = []
    last_product_idx = get_last_index(Product, "P") if add else 0
    for idx, item in enumerate(raw_products, start=last_product_idx+1):
        prod_id = f"P{idx:05d}"[:50]
        is_active = idx < first_inactive_idx

        products.append(
            Product(
                id=prod_id,
                title=item["title"],
                sku=item["sku"],
                price=item["price"]*550,
                category=item["category"],
                is_active=is_active,
            )
        )

    return products


def save_products_to_db(
    products: list[Any],
    registry:RunRegistry,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> int:
    """Persiste les instances de `Product` en base dans une transaction atomique."""

    if not products:
        return 0

    with transaction.atomic():
        created = Product.objects.bulk_create(
            products,
            batch_size=batch_size,
            ignore_conflicts=ignore_conflicts,
        )
    product_ids = list(Product.objects.values_list("id", flat=True))
    registry.product_ids.extend(product_ids)

    return len(created)


def generate_and_save_products(
    nbre_produit: int,
    registry:RunRegistry,
    add:bool,
    inactive_ratio: float = INACTIVE_RATIO,
    seed: int | None = None,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> tuple[list[Any], int]:
    """Génère les produits en mémoire puis les sauvegarde en base atomiquement."""
    products = generate_products(
        add=add,
        nbre_produit=nbre_produit,
        inactive_ratio=inactive_ratio,
        seed=seed,
    )
    count = save_products_to_db(
        products=products,
        registry=registry,
        batch_size=batch_size,
        ignore_conflicts=ignore_conflicts,
    )
    return products, count



#*********************************** Referentiel de vérité ****************************************

RANDOM_USER_SINGLE_URL = "https://randomuser.me/api/?results=1"

class OutcomeScenario(TypedDict):
    scenario: str
    message_range: tuple[int, int]

OUTCOME_SCENARIOS: dict[str, list[OutcomeScenario]] = {
    "complete_order": [
        ("commande_directe", (8, 13)),
        ("commande_multi_articles", (10, 16)),
    ],
    "incomplete_order": [
        ("adresse_manquante", (8, 14)),
        ("contact_manquant", (8, 14)),
        ("quantite_a_confirmer", (9, 15)),
    ],
    "no_order": [
        ("demande_information_catalogue", (6, 12)),
        ("comparaison_sans_achat", (8, 14)),
    ],
}


def _fetch_single_random_user_identity(fallback_index: int = 1) -> dict[str, str]:
    """Appelle l'API Random User Generator pour obtenir une identité et une adresse."""
    try:
        response = requests.get(RANDOM_USER_SINGLE_URL, timeout=10)
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        results = payload.get("results") or []
        if not results:
            raise ValueError("Réponse vide de Random User Generator")

        user = results[0]
        name = user.get("name") or {}
        location = user.get("location") or {}
        street = location.get("street") or {}

        prenom = (name.get("first") or f"Prenom{fallback_index}")[:100]
        nom = (name.get("last") or f"Nom{fallback_index}")[:100]
        phone = (user.get("phone") or f"+2217000{fallback_index:05d}")[:30]
        email = (user.get("email") or f"user{fallback_index}@example.com")[:254]

        street_number = street.get("number")
        street_name = street.get("name") or ""
        city = location.get("city") or ""
        country = location.get("country") or ""

        street_part = f"{street_number} {street_name}".strip() if street_number is not None else street_name.strip()
        address_parts = [part for part in (street_part, city.strip(), country.strip()) if part]
        address = ", ".join(address_parts) or f"Adresse {fallback_index}"

        return {
            "customer_nom": nom,
            "customer_prenom": prenom,
            "customer_phone": phone,
            "customer_email": email,
            "customer_address": address,
        }
    except (TimeoutError, ValueError) as exc:
        logger.warning("Échec appel réseau Random User (%s) : repli ponctuel.", exc)
        return {
            "customer_nom": f"Nom{fallback_index}",
            "customer_prenom": f"Prenom{fallback_index}",
            "customer_phone": f"+2217000{fallback_index:05d}",
            "customer_email": f"user{fallback_index}@example.com",
            "customer_address": f"Quartier {fallback_index}, Dakar",
        }



def _format_decimal(amount: Decimal) -> str:
    return f"{amount.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"


def generate_conversation_ground_truth(
    conversation: Conversation,
    products: list[Product] | None = None,
    seed: int=99,
    fallback_index: int = 1,
    num_items: int = 3,
    use_new_product:bool=False,
) -> ConversationGroundTruth:
    """
    Génère dynamiquement le référentiel de vérité (ground truth) JSON pour une conversation.
    Exclut les champs techniques/non ciblés : `idempotency_key`, `customer` (FK),
    `status`, `payment_status`, `amount_paid`, `cancel_reason`.
    """
    rng = random.Random(seed)
    if not use_new_product:
        _products = list(Product.objects.all())
    elif use_new_product and (products is None):
        raise ValueError("Une liste de produit est valide")
    else:
        _products = products

    selected_outcome = rng.choice(list(OUTCOME_SCENARIOS.keys()))
    if selected_outcome not in OUTCOME_SCENARIOS:
        raise ValueError(f"Outcome inconnu : {selected_outcome}")
    num_items = num_items if num_items < len(_products) else len(_products)
    if len(_products)==0:
        raise ValueError(
            f"Le catalogue est vide."
        )

    scenario, (min_msgs, max_msgs) = rng.choice(OUTCOME_SCENARIOS[selected_outcome])
    message_count = rng.randint(min_msgs, max_msgs)

    remote_identity = _fetch_single_random_user_identity(fallback_index=fallback_index)

    known_customer = getattr(conversation, "customer", None)
    base_identity = {
        "customer_nom": getattr(known_customer, "nom", None) or remote_identity["customer_nom"],
        "customer_prenom": getattr(known_customer, "prenom", None) or remote_identity["customer_prenom"],
        "customer_phone": getattr(known_customer, "phone", None) or remote_identity["customer_phone"],
        "customer_email": getattr(known_customer, "email", None) or remote_identity["customer_email"],
        "customer_address": remote_identity["customer_address"],
    }

    catalog_pool = _products

    if selected_outcome == "no_order":
        order_truth = OrderGroundTruth(
            customer_prenom= None,
            customer_nom= None,
            customer_phone= None,
            customer_email= None,
            customer_address= None,
            items= [],
            total_amount= "0.00",
        )

    elif selected_outcome == "complete_order":
        if not catalog_pool:
            raise ValueError("Aucun produit disponible pour générer une commande complète.")

        nb_items = rng.randint(1, num_items)
        picked_products = rng.sample(catalog_pool, k=nb_items)

        items: list[OrderItemGroundTruth] = []
        total = Decimal("0.00")

        for prod in picked_products:
            quantity = rng.randint(1, 3)
            unit_price = Decimal(str(prod.price)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            line_total = unit_price * quantity
            total += line_total

            items.append(
                {
                    "product_id": str(prod.id),
                    "sku": prod.sku,
                    "title": prod.title,
                    "quantity": quantity,
                    "unit_price": _format_decimal(unit_price),
                }
            )
        order_truth = OrderGroundTruth(
            **base_identity,
            items=items,
            total_amount=_format_decimal(total),
        )


    else:  # "incomplete_order"
        if not catalog_pool:
            raise ValueError("Aucun produit disponible pour générer une commande incomplète.")


        nb_items = rng.randint(1, num_items)
        picked_products = rng.sample(catalog_pool, k=nb_items)

        items: list[OrderItemGroundTruth] = []
        total = Decimal("0.00")
        can_compute_total = True

        for prod in picked_products:
            unit_price = Decimal(str(prod.price)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            if scenario == "quantite_a_confirmer":
                if rng.random() < 0.65:
                    quantity = None
                    can_compute_total = False
                else:
                    quantity = rng.randint(1, 3)
                    line_total = unit_price * quantity
                    total += line_total
            else:
                quantity = rng.randint(1, 3)
                line_total = unit_price * quantity
                total += line_total

            items.append(
                {
                    "product_id": str(prod.id),
                    "sku": prod.sku,
                    "title": prod.title,
                    "quantity": quantity,
                    "unit_price": _format_decimal(unit_price),
                }
            )

        incomplete_identity = base_identity.copy()
        if scenario == "adresse_manquante":
            incomplete_identity["customer_address"] = None
        if scenario == "contact_manquant":
            incomplete_identity["customer_phone"] = None
            incomplete_identity["customer_email"] = None


        order_truth = OrderGroundTruth(
            **incomplete_identity,
            items = items,
            total_amount = _format_decimal(total) if can_compute_total else None,
        )


    conversation_ground_truth_schema = ConversationGroundTruth(
        conversation_id = str(conversation.id),
        outcome = selected_outcome,
        scenario = scenario,
        message_count =  message_count,
        order_ground_truth = order_truth,   
    )

    return conversation_ground_truth_schema



#******************************* Prompt Generation for LLMs ****************************************


def build_message_ids(conv_id:str ,count: int, prefix: str = "M") -> list[str]:
    """Génère une liste séquentielle d'IDs de messages (ex. M-CONV00001-001, ...)."""
    clean_conv_id = conv_id.strip()
    if count < 0:
        raise ValueError(f"count doit être >= 0 (reçu : {count})")
    return [f"{prefix}-{clean_conv_id}-{idx:03d}" for idx in range(1, count+1)]


def build_messages_generation_prompt(
    ground_truth: ConversationGroundTruth,
    employee_sender_id: str | UUID,
    counterpart_sender_id: str | UUID,
    counterpart_role: str,
    message_ids: list[str | UUID],
) -> str:
    """
    Construit le prompt système/utilisateur pour générer les messages d'une conversation
    en respectant strictement le référentiel de vérité (ground truth).
    """

    expected_count = len(message_ids)
    allowed_ids_json = json.dumps(message_ids, ensure_ascii=False)
    ground_truth_json = ground_truth.model_dump_json()


    return f"""Tu es un générateur de conversations réalistes pour une boutique e-commerce.
Ta tâche est de produire exactement {expected_count} messages cohérents avec le référentiel de vérité (GROUND TRUTH) fourni.

### 1. Identifiants et acteurs autorisés
- Identifiants de messages à utiliser DANS L'ORDRE EXACT : {allowed_ids_json}
- Employé de la boutique (`sender_id`) : "{employee_sender_id}"
- Interlocuteur ({counterpart_role}) (`sender_id`) : "{counterpart_sender_id}"
- Aucun autre `id` de message ni aucun autre `sender_id` n'est autorisé.

### 2. Référentiel de vérité (GROUND TRUTH) à respecter à 100 %
<Ground Truth debut>
{ground_truth_json}
<Ground Truth fin>
"""



def message_validate(
    payload: Any,
    expected_message_ids: list[str | UUID],
    allowed_sender_ids: set[str | UUID] | list[str | UUID] | tuple[str | UUID, ...],
    expected_conversation_id: str | UUID | None = None,
) -> LLMConversationMessagesResponse:
    """
    Valide la structure et le contenu de la réponse du LLM selon
    `LLMConversationMessagesResponse`, et retourne un objet typé propre.
    """
    allowed_senders = set(allowed_sender_ids)

    if not isinstance(payload, LLMConversationMessagesResponse):
        raise ValueError("La réponse du LLM doit être un LLMConversationMessagesResponse")


    raw_conv_id = str(payload.conversation_id or "").strip()
    if expected_conversation_id is not None and raw_conv_id != expected_conversation_id:
        raise ValueError(
            f"conversation_id invalide : reçu '{raw_conv_id}', attendu '{expected_conversation_id}'."
        )

    raw_messages = payload.messages
    if not isinstance(raw_messages, list):
        raise ValueError("Le champ 'messages' doit être une liste.")

    if len(raw_messages) != len(expected_message_ids):
        raise ValueError(
            f"Nombre de messages invalide : reçu {len(raw_messages)}, attendu {len(expected_message_ids)}."
        )

    validated_messages: list[LLMMessageItem] = []

    for index, (item, expected_id) in enumerate(zip(raw_messages, expected_message_ids), start=1):
        if not isinstance(item, LLMMessageItem):
            raise ValueError(f"Message #{index} : un objet LLMMessageItem.")

        sender_id = str(item.sender_id or "").strip()
        if sender_id not in allowed_senders:
            raise ValueError(
                f"Message #{index} : sender_id '{sender_id}' non autorisé."
            )

        content = str(item.content or "").strip()
        if not content:
            raise ValueError(f"Message #{index} : le champ 'content' ne peut pas être vide.")

        validated_messages.append(
            LLMMessageItem(
                id=expected_id,
                sender_id=sender_id,
                content=content,
            )
        )

    return LLMConversationMessagesResponse(
        conversation_id=raw_conv_id or (expected_conversation_id or ""),
        messages=validated_messages,
    )


def build_message_instances(
    validated_response: LLMConversationMessagesResponse,
    conversation: Conversation,
    employee_sender_id: str | UUID,
    counterpart_sender_id: str | UUID,
) -> list[Any]:
    """
    Construit en mémoire (sans écrire en base) les instances `Message`
    à partir de la sortie validée par `message_validate`.
    """

    raw_messages = validated_response.messages
    sender_identities_by_id = {
        employee_sender_id:SenderIdentity.objects.get(id=employee_sender_id),
        counterpart_sender_id:SenderIdentity.objects.get(id=counterpart_sender_id)}

    instances: list[Message] = []
    for index, item in enumerate(raw_messages, start=1):
        msg_id = str(item.id or "").strip()
        sender_id = str(item.sender_id or "").strip()
        content = str(item.content or "").strip()

        sender = sender_identities_by_id.get(sender_id)
        if sender is None:
            raise ValueError(
                f"Message #{index} : SenderIdentity introuvable pour sender_id '{sender_id}'."
            )

        instances.append(
            Message(
                id=msg_id[:50],
                conversation=conversation,
                sender=sender,
                content=content,
            )
        )

    return instances


def save_messages_to_db(
    messages: list[Any],
    registry: RunRegistry,
    gt: ConversationGroundTruth,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> int:
    """
    Persiste les instances de `Message` en base dans une transaction atomique.
    Optionnellement, met à jour `conversation.last_processed_message` avec le dernier message.
    """

    if not messages:
        return 0
    ground_truth = build_conversation_ground_truth_model(gt)
    with transaction.atomic():
        created_messages = Message.objects.bulk_create(
            messages,
            batch_size=batch_size,
            ignore_conflicts=ignore_conflicts,
        )

        ground_truth.save()

    message_ids = list(Message.objects.values_list("id", flat=True))
    registry.conversation_ids.extend(message_ids)

    return {
        "created_messages":len(created_messages),
        "created_ground_truth": 1,
    }


def build_and_save_messages(
    validated_response: LLMConversationMessagesResponse,
    gt: ConversationGroundTruth,
    conversation: Conversation,
    registry: RunRegistry,
    employee_sender_id: str | UUID,
    counterpart_sender_id: str | UUID,
    batch_size: int = BULK_BATCH_SIZE,
    ignore_conflicts: bool = False,
) -> tuple[list[Any], int]:
    """Construit les instances `Message` en mémoire puis les sauvegarde atomiquement."""
    instances = build_message_instances(
        validated_response=validated_response,
        conversation=conversation,
        employee_sender_id=employee_sender_id,
        counterpart_sender_id=counterpart_sender_id,
    )
    count = save_messages_to_db(
        messages=instances,
        registry=registry,
        gt=gt,
        batch_size=batch_size,
        ignore_conflicts=ignore_conflicts,
    )
    return instances, count




#---------------------------- cleanup_created_objects ---------------------------
def cleanup_created_objects(registry: RunRegistry,
                            nb_conversation: int,
                            nb_failed_conversation: int,
                             db_lock: threading.Lock | None = None,
                            just_failed_conversation: bool = False
                            ) -> dict[str, int]:
    """
    Supprime UNIQUEMENT les objets créés lors du run courant, dans l'ordre inverse
    des dépendances pour éviter toute violation de clé étrangère.
    """


    def _run_delete() -> dict[str, int]:
        deleted_counts: dict[str, int] = {}
        with transaction.atomic():
            if just_failed_conversation and (nb_failed_conversation < 0.5*nb_conversation):

                if registry.conversation_ids:
                    cnt, _ = Conversation.objects.filter(pk__in=registry.failed_conversation_ids).delete()
                    deleted_counts["conversations"] = cnt
            else:
                if registry.message_ids:
                    cnt, _ = Message.objects.filter(pk__in=registry.message_ids).delete()
                    deleted_counts["messages"] = cnt

                if registry.conversation_ids:
                    cnt, _ = Conversation.objects.filter(pk__in=registry.conversation_ids).delete()
                    deleted_counts["conversations"] = cnt

            if registry.sender_identity_ids and not just_failed_conversation:
                cnt, _ = SenderIdentity.objects.filter(pk__in=registry.sender_identity_ids).delete()
                deleted_counts["sender_identities"] = cnt

            if registry.product_ids and not just_failed_conversation:
                cnt, _ = Product.objects.filter(pk__in=registry.product_ids).delete()
                deleted_counts["products"] = cnt

            if registry.customer_ids and not just_failed_conversation:
                cnt, _ = Customer.objects.filter(pk__in=registry.customer_ids).delete()
                deleted_counts["customers"] = cnt

            if registry.visitor_ids and not just_failed_conversation:
                cnt, _ = EngagedVisitor.objects.filter(pk__in=registry.visitor_ids).delete()
                deleted_counts["engaged_visitors"] = cnt

            if registry.employee_ids and not just_failed_conversation:
                cnt, _ = Employee.objects.filter(pk__in=registry.employee_ids).delete()
                deleted_counts["employees"] = cnt

        return deleted_counts

    if db_lock is not None:
        with db_lock:
            return _run_delete()
    return _run_delete()



#------------------------- export data in csv ------------------------------------
def _serialize_queryset_to_csv(queryset: Any, csv_path: Path, fieldnames: list[str]) -> int:
    """Écrit un QuerySet Django dans un fichier CSV encodé UTF-8."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(queryset)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for obj in rows:
            row_dict = {field: getattr(obj, field, "") for field in fieldnames}
            writer.writerow(row_dict)
    return len(rows)


def export_models_to_csv(
    registry: RunRegistry,
    output_dir: str | Path,
    *,
    export_only_run_ids: bool = True,
) -> dict[str, str]:

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported_files: dict[str, str] = {}

    specs: list[tuple[str, Any, list[str] | None, list[str]]] = [
        (
            "engaged_visitors",
            EngagedVisitor.objects.all(),
            registry.visitor_ids if export_only_run_ids else None,
            ["id", "created_at"],
        ),
        (
            "customers",
            Customer.objects.all(),
            registry.customer_ids if export_only_run_ids else None,
            ["id", "nom", "prenom", "email", "phone"],
        ),
        (
            "employees",
            Employee.objects.all(),
            registry.employee_ids if export_only_run_ids else None,
            ["id", "nom", "prenom", "username"],
        ),
        (
            "sender_identities",
            SenderIdentity.objects.all(),
            registry.sender_identity_ids if export_only_run_ids else None,
            ["id", "sender_type", "engaged_visitor", "customer", "employee"],
        ),
        (
            "products",
            Product.objects.all(),
            registry.product_ids if export_only_run_ids else None,
            ["id", "sku", "title", "price", "is_active", "category"],
        ),
        (
            "conversations",
            Conversation.objects.all(),
            registry.conversation_ids if export_only_run_ids else None,
            ["id", "customer", "engaged_visitor", "employee", "last_processed_message"],
        ),
        (
            "messages",
            Message.objects.all().order_by("id"),
            registry.message_ids if export_only_run_ids else None,
            ["id", "conversation", "sender", "content"],
        ),
    ]

    for model_key, qs, ids_filter, fieldnames in specs:

        target_qs = qs.filter(pk__in=ids_filter) if ids_filter is not None else qs
        if not target_qs.exists():
            logger.info("Export CSV '%s' ignoré : aucune donnée à exporter.", model_key)
            continue
        
        target_qs = qs.filter(pk__in=ids_filter) if ids_filter is not None else qs
        csv_file = out_dir / f"{model_key}.csv"
        count = _serialize_queryset_to_csv(target_qs, csv_file, fieldnames)
        exported_files[model_key] = str(csv_file)
        logger.info("Export CSV '%s' : %d lignes -> %s", model_key, count, csv_file)

    gt_path = out_dir / "ground_truths.json"
    with gt_path.open("w", encoding="utf-8") as f:
        json.dump(registry.ground_truths, f, ensure_ascii=False, indent=2)
    exported_files["ground_truths"] = str(gt_path)

    return exported_files


#------------------------- executer en parallèle la conversation graph ------------------------
#------------------------------- voir conversation_graph.py (utils) -----------------------
def _run_single_conversation_thread(
    compiled_graph: Any,
    base_state: dict[str, Any],
    registry: RunRegistry,
) -> dict[str, Any]:
    """
    Exécute le graphe conversationnel dans un thread dédié en fermant proprement
    la connexion Django à la fin du thread pour éviter toute fuite de connexion.
    """
    try:
        result: dict[str, Any] = compiled_graph.invoke(base_state, config={
            "configurable": {
                "thread_id": base_state["conversation_id"]
            }
        })
        if result.get("ground_truth"):
            registry.record_ground_truth(base_state["conversation_id"],
                                          result["ground_truth"].model_dump(mode="json"))
        if result.get("saved_message_ids"):
            registry.add_messages(result["saved_message_ids"])
        return result
    finally:
        connection.close()


def orchestrate(
    *,
    conversation_jobs: list[ConversationGraphState],
    compiled_graph: Any,
    registry: RunRegistry,
    output_dir: str | Path,
    max_workers: int = 1,
    db_lock: threading.Lock | None = None,
    ) -> dict[str, Any]:
    """
    Orchestre l'exécution concurrente du graphe unitaire par conversation,
    gère le nettoyage ciblé en cas d'échec, puis exécute l'export CSV global par modèle.
    """
    lock = db_lock or threading.Lock()
    results: list[ConversationGraphState] = []
    failed_conversations: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_job = {
            executor.submit(
                _run_single_conversation_thread,
                compiled_graph,
                job_state,
                registry,
            ): job_state
            for job_state in conversation_jobs
        }

        for future in as_completed(future_to_job):
            job_state = future_to_job[future]
            conv_id = job_state["conversation_id"]
            try:
                res = future.result()
                results.append(res)
                if res.get("status") != "success":
                    failed_conversations.append(
                        {
                            "conversation_id": conv_id,
                            "error_step": res.get("error_step"),
                            "error_message": res.get("error_message"),
                        }
                    )
                    with lock:
                        registry.failed_conversation_ids.append(conv_id)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Exception non gérée sur conversation %s", conv_id)
                failed_conversations.append(
                    {
                        "conversation_id": conv_id,
                        "error_step": "thread_execution",
                        "error_message": str(exc),
                    }
                )
                with lock:
                    registry.failed_conversation_ids.append(conv_id)

    if failed_conversations:
        deleted = cleanup_created_objects(
            registry,
            nb_conversation=len(conversation_jobs),
            nb_failed_conversation=len(failed_conversations),
            db_lock=lock)
        rolled_back = True if deleted.get("employees", None) else False
        return {
            "status": "rolled_back" if rolled_back else "completed_with_errors",
            "failed_conversations": failed_conversations,
            "processed_count": len(conversation_jobs) - len(failed_conversations),
            "deleted_counts": deleted,
            "csv_exports": {},
        }

    csv_exports = export_models_to_csv(registry, output_dir=output_dir, export_only_run_ids=True)
    return {
        "status": "succes" if failed_conversations else "success",
        "failed_conversations": failed_conversations,
        "processed_count": len(conversation_jobs),
        "deleted_counts": 0,
        "csv_exports": csv_exports,
    }


#-------------------- construire un model ConversationGroundTruthModel --------------------
# à partir d'un objet de classe ConversationGroundTruth ----------------

def build_conversation_ground_truth_model(
    gt: ConversationGroundTruth,
) -> ConversationGroundTruthModel:
    """
    Convertit une instance Pydantic ConversationGroundTruth en instance
    ConversationGroundTruthModel (non sauvegardée en base ; appeler .save()
    ou utiliser update_or_create selon le besoin).
    """
    order_gt: OrderGroundTruth = gt.order_ground_truth
    order_payload: dict[str, Any] = order_gt.model_dump(mode="json")
    conversation = get_object_or_404(
        Conversation,
        pk=gt.conversation_id,
    )

    return ConversationGroundTruthModel(
        conversation=conversation,
        outcome=gt.outcome,
        scenario=gt.scenario,
        message_count=gt.message_count,
        customer_nom=order_gt.customer_nom,
        customer_prenom=order_gt.customer_prenom,
        customer_phone=order_gt.customer_phone,
        customer_email=order_gt.customer_email,
        customer_address=order_gt.customer_address,
        total_amount=order_gt.total_amount,
        order_ground_truth=order_payload,
    )


#On recommence à partir si plus de la moitié des conversations sont out on annule tout

# Ajouter des variables pour la génération par à coup


