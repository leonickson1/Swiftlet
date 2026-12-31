//
//  DatabasePatcher.swift
//  macai
//
//  Created by Renat Notfullin on 08.09.2024.
//
//  Swiftlet Chat: first-launch setup only. macai's upgrade patches for older
//  macai databases were removed, since this app always starts from its own
//  fresh database.
//  Modified for Swiftlet Chat (see NOTICE).
//

import CoreData
import Foundation

class DatabasePatcher {
    static let swiftletServiceType = "swiftlet"

    /// Adds the default assistants and, when no service exists yet, a Swiftlet
    /// service that points at the first model found in ~/models.
    static func prepareDatabase(context: NSManagedObjectContext) {
        addDefaultPersonasIfNeeded(context: context)
        addSwiftletServiceIfNeeded(context: context)
    }

    static func addSwiftletServiceIfNeeded(context: NSManagedObjectContext) {
        let request = NSFetchRequest<APIServiceEntity>(entityName: "APIServiceEntity")
        request.fetchLimit = 1
        guard (try? context.count(for: request)) == 0 else { return }

        let service = APIServiceEntity(context: context)
        service.id = UUID()
        service.name = "Swiftlet"
        service.type = swiftletServiceType
        service.url = URL(string: AppConstants.defaultApiConfigurations[swiftletServiceType]!.url)
        service.model = SwiftletModels.discover().first?.path ?? ""
        // The server keeps the conversation it last answered, so resending the
        // whole chat costs nothing; cutting it would make every turn re-read it.
        service.contextSize = 1000
        service.useStreamResponse = true
        service.generateChatNames = true
        service.tokenIdentifier = UUID().uuidString
        service.addedDate = Date()
        service.isDefault = true

        let personas = NSFetchRequest<PersonaEntity>(entityName: "PersonaEntity")
        personas.predicate = NSPredicate(format: "name == %@", AppConstants.PersonaPresets.defaultAssistant.name)
        service.defaultPersona = try? context.fetch(personas).first

        do {
            try context.save()
        }
        catch {
            print("Failed to add the Swiftlet service: \(error)")
        }
    }

    static func addDefaultPersonasIfNeeded(context: NSManagedObjectContext, force: Bool = false) {
        let defaults = UserDefaults.standard
        if force || !defaults.bool(forKey: AppConstants.defaultPersonasFlag) {
            for (index, persona) in AppConstants.PersonaPresets.allPersonas.enumerated() {
                let newPersona = PersonaEntity(context: context)
                newPersona.name = persona.name
                newPersona.color = persona.color
                newPersona.systemMessage = persona.message
                newPersona.addedDate = Date()
                newPersona.temperature = persona.temperature
                newPersona.id = UUID()
                newPersona.order = Int16(index)
            }

            do {
                try context.save()
                defaults.set(true, forKey: AppConstants.defaultPersonasFlag)
                print("Default assistants added successfully")
            }
            catch {
                print("Failed to add default assistants: \(error)")
            }
        }
    }
}
