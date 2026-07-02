import os
import re
import asyncio
from datetime import datetime, timezone
from typing import Dict, Any, Optional
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
from loguru import logger
from agents.utils.mongo_executor import mongo_to_thread


class AsteriskCallsService:
    """Service to store and retrieve Asterisk call data in MongoDB."""
    
    def __init__(self, mongo_url: str = None, database_name: str = "unleashx_calls"):
        """
        Initialize the AsteriskCallsService with MongoDB connection.
        
        Args:
            mongo_url: MongoDB connection URL (defaults to env variable)
            database_name: Name of the database to use
        """
        self.mongo_url = mongo_url or os.getenv("MONGO_DB_URL", "mongodb://43.204.206.231:27017/")
        self.database_name = database_name
        self.client: Optional[MongoClient] = None
        self.database: Optional[Database] = None
        self.asterisk_calls_collection: Optional[Collection] = None
        
        # Initialize connection
        self._connect()
    
    def _connect(self):
        """Establish connection to MongoDB."""
        try:
            # Configure MongoDB client with connection pooling for concurrent operations
            self.client = MongoClient(
                self.mongo_url,
                serverSelectionTimeoutMS=5000,
                maxPoolSize=100,  # Hard cap — protects against runaway bursts
                minPoolSize=1,    # Lazy pool: start with a single connection, grow on demand
                maxIdleTimeMS=45000,  # Close idle connections after 45 seconds
                connectTimeoutMS=5000,
                socketTimeoutMS=5000
            )
            # Test connection
            self.client.admin.command('ping')
            self.database = self.client[self.database_name]
            self.asterisk_calls_collection = self.database["asterisk_calls"]
            
            # Create indexes for better performance
            self._create_indexes()
            
            logger.info(f"✅ Connected to MongoDB for Asterisk calls: {self.mongo_url}")
            logger.info(f"📊 Using database: {self.database_name}")
            logger.info(f"📊 Collection: asterisk_calls")
            
        except (ConnectionFailure, ServerSelectionTimeoutError) as e:
            logger.error(f"❌ Failed to connect to MongoDB: {e}")
            self.client = None
            self.database = None
            self.asterisk_calls_collection = None
    
    def _create_indexes(self):
        """Create database indexes for better query performance."""
        try:
            if self.asterisk_calls_collection is not None:
                # Index on uuid for fast lookups
                self.asterisk_calls_collection.create_index("uuid", unique=True)
                # Index on provider for filtering
                self.asterisk_calls_collection.create_index("provider")
                # Index on direction for filtering
                self.asterisk_calls_collection.create_index("direction")
                # Index on did (DID number) for filtering
                self.asterisk_calls_collection.create_index("did")
                # Index on caller for filtering
                self.asterisk_calls_collection.create_index("caller")
                # Index on timestamp for time-based queries
                self.asterisk_calls_collection.create_index("timestamp")
                # Index on x_uui for matching with Ozonetel calls (call_session_id)
                self.asterisk_calls_collection.create_index("x_uui")
                
                logger.info("📊 Database indexes created successfully for asterisk_calls")
        except Exception as e:
            logger.warning(f"⚠️ Could not create indexes: {e}")
    
    def is_connected(self) -> bool:
        """Check if MongoDB connection is active."""
        try:
            if self.client:
                self.client.admin.command('ping')
                return True
        except:
            pass
        return False
    
    def _reconnect(self):
        """Attempt to reconnect to MongoDB."""
        logger.info("🔄 Attempting to reconnect to MongoDB...")
        self._connect()
    
    def store_asterisk_call(self, call_data: Dict[str, Any]) -> bool:
        """
        Store Asterisk call data in MongoDB.
        
        Args:
            call_data: Dictionary containing call data from Asterisk
                Expected fields: uuid, provider, direction, did, caller
        
        Returns:
            bool: True if stored successfully, False otherwise
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot store Asterisk call - MongoDB not connected")
                    return False
            
            # Extract required fields
            uuid = call_data.get("uuid", "")
            provider = call_data.get("provider", "")
            direction = call_data.get("direction", "")
            did = call_data.get("did", "")
            caller = call_data.get("caller", "")
            
            # Extract x_uui from original_data (this is the call_session_id used for matching)
            x_uui = call_data.get("x_uui") or call_data.get("X_UUI") or call_data.get("x-uui")
            
            # Validate required fields
            if not uuid:
                logger.error("❌ Cannot store Asterisk call - uuid is required")
                return False
            
            # Prepare document for MongoDB
            asterisk_call_doc = {
                # Required fields from Asterisk
                "uuid": uuid,
                "provider": provider,
                "direction": direction,
                "did": did,
                "caller": caller,
                
                # x_uui field (call_session_id for matching with Ozonetel)
                "x_uui": x_uui,
                
                # Timestamp
                "timestamp": datetime.now(timezone.utc).isoformat(),
                
                # Store all original data for reference
                "original_data": call_data.copy(),
                
                # Storage metadata
                "created_at": datetime.now(timezone.utc).isoformat(),
                "storage_version": "1.0"
            }
            
            # Check if record already exists (by uuid)
            existing_record = self.asterisk_calls_collection.find_one({"uuid": uuid})
            
            if existing_record:
                logger.info(f"📋 Asterisk call record already exists for uuid: {uuid}, updating...")
                # Update existing record
                result = self.asterisk_calls_collection.update_one(
                    {"uuid": uuid},
                    {"$set": asterisk_call_doc}
                )
                if result.modified_count > 0:
                    logger.info(f"✅ Updated Asterisk call record for uuid: {uuid}")
                    return True
                else:
                    logger.warning(f"⚠️ No changes made to Asterisk call record for uuid: {uuid}")
                    return True  # Still consider it success if record exists
            else:
                # Insert new record
                result = self.asterisk_calls_collection.insert_one(asterisk_call_doc)
                if result.inserted_id:
                    logger.info(f"✅ Stored Asterisk call record for uuid: {uuid}")
                    logger.debug(f"   Provider: {provider}, Direction: {direction}, DID: {did}, Caller: {caller}")
                    return True
                else:
                    logger.error(f"❌ Failed to insert Asterisk call record for uuid: {uuid}")
                    return False
                    
        except Exception as e:
            logger.error(f"❌ Error storing Asterisk call: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    async def store_asterisk_call_async(self, call_data: Dict[str, Any]) -> bool:
        """
        Store Asterisk call data without blocking the event loop.

        Runs sync MongoDB code in dedicated Mongo executor.
        """
        try:
            return await mongo_to_thread(self.store_asterisk_call, call_data, timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("⚠️ MongoDB timeout storing Asterisk call data")
            return False
        except Exception as e:
            logger.error(f"❌ Error storing Asterisk call asynchronously: {e}")
            return False
    
    def get_asterisk_call_by_uuid(self, uuid: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve Asterisk call data by UUID.
        
        Handles UUIDs in both formats:
        - With dashes: 87101634-3d97-4071-bc10-d2eeab172961
        - Without dashes: 871016343d974071bc10d2eeab172961
        
        Args:
            uuid: The UUID of the call to retrieve
        
        Returns:
            Dictionary containing call data or None if not found
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve Asterisk call - MongoDB not connected")
                    return None
            
            if not uuid:
                return None
            
            # Try direct lookup first
            call_record = self.asterisk_calls_collection.find_one({"uuid": uuid})
            if call_record:
                # Convert ObjectId to string for JSON serialization
                call_record["_id"] = str(call_record["_id"])
                return call_record
            
            # If not found and UUID is 32 chars (no dashes), try with dashes
            if len(uuid) == 32 and '-' not in uuid:
                uuid_with_dashes = f"{uuid[:8]}-{uuid[8:12]}-{uuid[12:16]}-{uuid[16:20]}-{uuid[20:]}"
                call_record = self.asterisk_calls_collection.find_one({"uuid": uuid_with_dashes})
                if call_record:
                    call_record["_id"] = str(call_record["_id"])
                    logger.debug(f"✅ Found Asterisk call by UUID (with dashes): {uuid_with_dashes}")
                    return call_record
            
            # If not found and UUID has dashes, try without dashes
            if '-' in uuid:
                uuid_without_dashes = uuid.replace('-', '')
                call_record = self.asterisk_calls_collection.find_one({"uuid": uuid_without_dashes})
                if call_record:
                    call_record["_id"] = str(call_record["_id"])
                    logger.debug(f"✅ Found Asterisk call by UUID (without dashes): {uuid_without_dashes}")
                    return call_record
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Error retrieving Asterisk call by uuid {uuid}: {e}")
            return None
    
    def get_asterisk_call_by_x_uui(self, x_uui: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve Asterisk call data by x_uui (call_session_id).
        
        This is used to match Asterisk calls with Ozonetel calls.
        The x_uui field contains the same ID that was sent in the "Name" field to Ozonetel.
        
        Args:
            x_uui: The x_uui (call_session_id) to look up
        
        Returns:
            Dictionary containing call data or None if not found
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve Asterisk call - MongoDB not connected")
                    return None
            
            if not x_uui:
                return None
            
            # Look up by x_uui field
            call_record = self.asterisk_calls_collection.find_one({"x_uui": x_uui})
            if call_record:
                # Convert ObjectId to string for JSON serialization
                call_record["_id"] = str(call_record["_id"])
                logger.debug(f"✅ Found Asterisk call by x_uui: {x_uui}")
                return call_record
            
            # Also try looking in original_data.x_uui (for backward compatibility)
            call_record = self.asterisk_calls_collection.find_one({"original_data.x_uui": x_uui})
            if call_record:
                call_record["_id"] = str(call_record["_id"])
                logger.debug(f"✅ Found Asterisk call by original_data.x_uui: {x_uui}")
                return call_record
            
            logger.debug(f"⚠️ No Asterisk call found for x_uui: {x_uui}")
            return None
            
        except Exception as e:
            logger.error(f"❌ Error retrieving Asterisk call by x_uui {x_uui}: {e}")
            return None

    def get_recent_asterisk_call_by_caller_suffix(
        self,
        caller_suffix: str,
        max_age_minutes: int = 10,
        provider: Optional[str] = None,
        direction: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Find the most recent call whose caller ends with the provided digits."""
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve Asterisk call - MongoDB not connected")
                    return None

            digits = "".join(ch for ch in str(caller_suffix or "") if ch.isdigit())
            if len(digits) < 10:
                logger.debug("⚠️ Caller suffix too short for lookup: {}", caller_suffix)
                return None
            caller_last_10 = digits[-10:]

            from datetime import timedelta
            cutoff_time = datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes)
            cutoff_iso = cutoff_time.isoformat()

            query: Dict[str, Any] = {
                "caller": {"$regex": f"{re.escape(caller_last_10)}$"},
                "timestamp": {"$gte": cutoff_iso},
            }
            if provider:
                query["provider"] = provider
            if direction:
                query["direction"] = direction

            call_record = self.asterisk_calls_collection.find_one(
                query,
                sort=[("timestamp", -1)],
            )
            if call_record:
                call_record["_id"] = str(call_record["_id"])
                logger.debug(
                    "✅ Found Asterisk call by caller last10: {} (provider={}, direction={})",
                    caller_last_10,
                    provider,
                    direction,
                )
                return call_record

            logger.debug(
                "⚠️ No Asterisk call found by caller last10: {} (provider={}, direction={})",
                caller_last_10,
                provider,
                direction,
            )
            return None
        except Exception as e:
            logger.error(f"❌ Error retrieving Asterisk call by caller suffix {caller_suffix}: {e}")
            return None
    
    def get_most_recent_asterisk_call_with_x_uui(self, max_age_minutes: int = 5) -> Optional[Dict[str, Any]]:
        """
        Get the most recent Asterisk call that has an x_uui field.
        
        This is useful for matching when UUID is not available in WebSocket URL.
        
        Args:
            max_age_minutes: Maximum age in minutes for the call (default: 5 minutes)
        
        Returns:
            Dictionary containing call data or None if not found
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot retrieve Asterisk call - MongoDB not connected")
                    return None
            
            from datetime import timedelta
            cutoff_time = datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes)
            cutoff_iso = cutoff_time.isoformat()
            
            # Query for most recent Asterisk call with x_uui
            call_record = self.asterisk_calls_collection.find_one(
                {
                    "x_uui": {"$exists": True, "$ne": None},
                    "timestamp": {"$gte": cutoff_iso}
                },
                sort=[("timestamp", -1)]  # Most recent first
            )
            
            if call_record:
                # Convert ObjectId to string for JSON serialization
                call_record["_id"] = str(call_record["_id"])
                logger.debug(f"✅ Found most recent Asterisk call with x_uui: {call_record.get('x_uui')}")
                return call_record
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Error retrieving most recent Asterisk call: {e}")
            return None
        
    def store_twillio_call_data(self, call_data: Dict[str, Any]) -> bool:
        """
        Store Twillio call data in MongoDB.
        
        Args:
            call_data: Dictionary containing call data from Twillio
                Expected fields: uuid, provider, direction, did, caller
        
        Returns:
            bool: True if stored successfully, False otherwise
        """
        try:
            if not self.is_connected():
                self._reconnect()
                if not self.is_connected():
                    logger.error("❌ Cannot store Asterisk call - MongoDB not connected")
                    return False
            # Extract required fields
            uuid = call_data.get("uuid", "")
            provider = call_data.get("provider", "")
            direction = call_data.get("direction", "")
            twillio_number = call_data.get("twilio_number")
            did = call_data.get("did", "")
            callsid = call_data.get("callsid") or call_data.get("CallSid", "")
            account_sid = call_data.get("account_sid", "")
            sip_call_id = call_data.get("sip_call_id", "")
            source_ip = call_data.get("source_ip", "")

            # Validate required fields
            if not uuid:
                logger.error("❌ Cannot store Twillio call - uuid is required")
                return False
            
            # Prepare document for MongoDB
            twillio_call_doc = {
                # Required fields from Asterisk
                "uuid": uuid,
                "provider": provider,
                "direction": direction,
                "caller": twillio_number,
                "did": did,
                "callsid": callsid,
                "account_sid": account_sid,
                "sip_call_id": sip_call_id,
                "source_ip": source_ip,
                
                # Timestamp
                "timestamp": datetime.now(timezone.utc).isoformat(),
                
                # Store all original data for reference
                "original_data": call_data.copy(),
                
                # Storage metadata
                "created_at": datetime.now(timezone.utc).isoformat(),
                "storage_version": "1.0"
            }

            # Check if record already exists (by uuid)
            existing_record = self.asterisk_calls_collection.find_one({"uuid": uuid})

            if existing_record:
                logger.info(f"📋 Twillio call record already exists for uuid: {uuid}, updating...")
                # Update existing record
                result = self.asterisk_calls_collection.update_one(
                    {"uuid": uuid},
                    {"$set": twillio_call_doc}
                )
                if result.modified_count > 0:
                    logger.info(f"✅ Updated Twillio call record for uuid: {uuid}")
                    return True
                else:
                    logger.warning(f"⚠️ No changes made to Twillio call record for uuid: {uuid}")
                    return True  # Still consider it success if record exists
            else:
                # Insert new record
                result = self.asterisk_calls_collection.insert_one(twillio_call_doc)
                if result.inserted_id:
                    logger.info(f"✅ Stored Twillio call record for uuid: {uuid}")
                    logger.debug(f"   Provider: {provider}, Direction: {direction}, DID: {did}")
                    return True
                else:
                    logger.error(f"❌ Failed to insert Twillio call record for uuid: {uuid}")
                    return False
                    
        except Exception as e:
            logger.error(f"❌ Error storing Asterisk call: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    async def store_twillio_call_data_async(self, call_data: Dict[str, Any]) -> bool:
        """
        Store Twillio call data without blocking the event loop.

        Runs sync MongoDB code in dedicated Mongo executor.
        """
        try:
            return await mongo_to_thread(self.store_twillio_call_data, call_data, timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("⚠️ MongoDB timeout storing Twillio call data")
            return False
        except Exception as e:
            logger.error(f"❌ Error storing Twillio call asynchronously: {e}")
            return False


# Create singleton instance
asterisk_calls_service = AsteriskCallsService()

