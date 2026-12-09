from django.contrib import admin 
from .models import ( EngagedVisitor, Customer, Employee, Conversation, Message, SenderIdentity, Product, )

@admin.register(EngagedVisitor) 
class EngagedVisitorAdmin(admin.ModelAdmin): 
    list_display = ("id", "session_id", "first_seen_at")

@admin.register(Customer) 
class CustomerAdmin(admin.ModelAdmin): 
    list_display = ("id", "nom", "prenom", "email", "phone")

@admin.register(Employee) 
class EmployeeAdmin(admin.ModelAdmin): 
    list_display = ("id", "username", "nom", "prenom")

@admin.register(Conversation) 
class ConversationAdmin(admin.ModelAdmin): 
    list_display = ("id", "employee", "customer", "engagedVisitor", "created_at")

@admin.register(Message) 
class MessageAdmin(admin.ModelAdmin): 
    list_display = ("id", "conversation", "sender", "sent_at")

@admin.register(SenderIdentity) 
class SenderIdentityAdmin(admin.ModelAdmin): 
    list_display = ( "id", "sender_type", "engaged_visitor", "customer", "employee", )

@admin.register(Product) 
class ProductAdmin(admin.ModelAdmin): 
    list_display = ("id", "title", "sku", "price", "category", "is_active")