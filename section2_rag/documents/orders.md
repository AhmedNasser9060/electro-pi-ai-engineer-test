# QuickBite Order Policy

QuickBite is a food delivery application operating in Cairo and Giza.

Each order has one of the following statuses:

- Pending: the restaurant has not accepted the order yet.
- Preparing: the restaurant is preparing the food.
- Out for delivery: the courier has collected the order.
- Delivered: the customer has received the order.
- Cancelled: the order will not be delivered.

A customer may cancel an order without a fee only while its status is Pending.
After the restaurant accepts the order, cancellation may require support review.

The delivery time displayed in the application is an estimate and may change
because of traffic, weather, restaurant preparation time, or courier demand.

Customers can track active orders from the Orders screen using the order ID.
