' ==============================================================================
' Amane Desktop Companion - Standalone Silent VBScript Launcher
' Double-clicking this script launches Amane in the background with zero console
' window or terminal attachment, independent of any IDE or terminal session.
' ==============================================================================

Option Explicit

Dim fso, shell, scriptDir, pythonwPath, launcherPath, cmd, arg

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

' Script directory is project root
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)

' Pixi pythonw executable (windowless Python) and desktop app entrypoint
pythonwPath = scriptDir & "\.pixi\envs\default\pythonw.exe"
launcherPath = scriptDir & "\src\amane\desktop\launcher.py"

If Not fso.FileExists(pythonwPath) Then
    MsgBox "Pixi environment not found:" & vbCrLf & pythonwPath & vbCrLf & vbCrLf & _
           "Please run 'pixi install' first.", vbCritical, "Amane Launcher Error"
    WScript.Quit 1
End If

shell.CurrentDirectory = scriptDir

' Only the launcher's simple flags are supported by the silent entry point.
cmd = """" & pythonwPath & """ """ & launcherPath & """"
For Each arg In WScript.Arguments
    Select Case arg
        Case "--status", "--activate", "--allow-multiple", "--help", "-h"
            cmd = cmd & " " & arg
        Case Else
            WScript.Quit 2
    End Select
Next

' Run completely hidden (window style 0), do not wait for exit (False)
shell.Run cmd, 0, False

Set shell = Nothing
Set fso = Nothing
